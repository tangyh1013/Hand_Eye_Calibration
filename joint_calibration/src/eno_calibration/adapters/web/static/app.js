const $ = id => document.getElementById(id);
let token = '', busy = false, first = true;
let cameraPreview = 'waiting';
let currentState=null, serverTime=0, clockReceipt=0;
const reasons = {ready:'已在框内',board_not_detected:'未检测到完整板',move_into_guide:'请移入框内',board_too_small:'棋盘角点间距偏小',corner_margin_too_small:'棋盘角点过于靠近画面边缘',board_projection_failed:'等待完整画面'};
const stages = {
 starting:[0,'准备预览','正在准备四路相机画面。'],
 preview:[0,'将标定板放入框内','完整板面应位于引导框内，保持清晰、无遮挡。请切换查看四路画面。'],
 capturing:[1,'正在采集姿态','保持标定板固定。正在按所选组的采集计划执行。'],
 fitting:[2,'正在计算外参','采集已完成，正在独立优化本组四个相机的外参与关节零偏。'],
 review:[3,'确认标定结果','查看各相机的重投影误差和双目基线，确认是否保存外参。'],
 complete:[3,'标定完成','外参配置已保存，可下载本次结果。'],
 discarded:[3,'本次外参未保存','采集数据和求解记录已保留。'],
 cancelling:[1,'正在停止','正在结束当前步骤，已采集的数据会保留。'],
 cancelled:[0,'本次标定已停止','没有发布本次配置。重新运行 run.sh，可在终端选择下一次标定。'],
 error:[0,'本次流程未完成','已保留本次记录。请查看错误提示后重新启动。']
};
const capturedStages=new Set(['fitting','review','complete','discarded']);
function showPlacementGuide(s){
 const guide=$('placement-guide');
 const placement=s?.placement_guide;
 const visible=!!placement&&cameraPreview==='ready'&&s.fresh;
 guide.hidden=!visible;
 if(visible){
  const [x0,y0,x1,y1]=placement.bounds;
  guide.style.inset=[y0,1-x1,1-y1,x0].map(value=>value*100+'%').join(' ');
 }
 const legend=$('guide-legend');
 legend.hidden=!s?.simulation_only&&!visible;
 legend.querySelector('span').textContent=s?.simulation_only?'引导框':'摆板参考框';
 $('board-legend').hidden=!s?.simulation_only;
 const station=placement?.station;
 $('placement-help').hidden=!station;
 if(station){
  const {distance_axis_m:distance,lateral_m:lateral,yaw_offset_deg:yaw}=station;
  const side=value=>value<0?'右':'左';
  const facing=s.group==='front'?'车头':'车尾方向';
  const offset=lateral===0?'底盘中心对准棋盘中线':
   '从机器人看向棋盘，底盘中心在棋盘中线'+side(lateral)+'侧约 '+Math.abs(lateral).toFixed(2)+' m';
  const angle=yaw===0?facing+'正对棋盘':
   '以垂直面向板面为 0°，'+facing+'向'+side(yaw)+'偏约 '+Math.abs(yaw).toFixed(0)+'°';
  $('placement-dimensions').textContent='底盘中心到板面的垂直距离约 '+distance.toFixed(2)+' m。'+offset+'。'+angle+'。';
 }
}
function showCameraStatus(s){
 showPlacementGuide(s);
 if(['error','cancelled','discarded'].includes(s.state)){
  $('fresh').textContent=cameraPreview==='ready'?'最后一帧（已停止更新）':'画面已停止';
  if(cameraPreview!=='ready'){
   const placeholder=$('placeholder');
   placeholder.querySelector('p').textContent='本次会话已结束';
   placeholder.querySelector('.spinner').hidden=true;
  }
 }else if(cameraPreview==='waiting'){$('fresh').textContent='等待所选相机画面';}
 else if(cameraPreview==='error'){$('fresh').textContent='所选相机画面连接失败';}
 else{
  const liveVideo=s.state==='capturing'&&Number.isFinite(s.video?.timestamp)&&s.server_time-s.video.timestamp<=2;
  $('fresh').textContent=s.fresh||liveVideo?'画面已更新':capturedStages.has(s.state)?'最后采集画面':'等待新画面';
 }
}
function changeCamera(){
 const option=$('camera').selectedOptions[0];
 if(!option)return;
 const previous=$('video');
 previous.removeAttribute('src');
 const video=previous.cloneNode(false);
 const placeholder=$('placeholder');
 const message=placeholder.querySelector('p'),spinner=placeholder.querySelector('.spinner');
 cameraPreview='waiting';
 showPlacementGuide(currentState);
 $('fresh').textContent='正在切换画面';
 message.textContent='等待'+option.textContent+'画面';
 spinner.hidden=false;
 placeholder.hidden=false;
 video.addEventListener('load',()=>{
  if(!video.isConnected)return;
  if(video.naturalWidth&&video.naturalHeight){
   video.parentElement.style.aspectRatio=video.naturalWidth+' / '+video.naturalHeight;
  }
  cameraPreview='ready';
  showCameraStatus(currentState);
  placeholder.hidden=true;
 },{once:true});
 video.addEventListener('error',()=>{
  if(!video.isConnected)return;
  cameraPreview='error';
  message.textContent=option.textContent+'画面连接失败';
  spinner.hidden=true;
  placeholder.hidden=false;
  showCameraStatus(currentState);
 },{once:true});
 previous.replaceWith(video);
 video.src='/video.mjpg?camera='+encodeURIComponent(option.value);
}
$('camera').addEventListener('change',changeCamera);
function showResult(s){
 const result=s.result;
 const metrics=result?.reprojection;
 const waiting=s.state==='review';
 $('result-panel').hidden=!metrics;
 $('result-actions').hidden=!waiting;
 $('save-result').disabled=busy||!result?.can_save;
 $('discard-result').disabled=busy;
 if(!metrics)return;
 const format=value=>Number.isFinite(value)?value.toFixed(3):'—';
 const row=(label,train,validation)=>{
  const tr=document.createElement('tr');
  const heading=document.createElement('th');
  heading.scope='row';
  heading.textContent=label;
  tr.append(heading);
  for(const value of [train,validation]){
   const td=document.createElement('td');
   td.textContent=format(value);
   td.classList.toggle('above-limit',Number.isFinite(value)&&value>=result.rms_limit_px);
   tr.append(td);
  }
  return tr;
 };
 const {train,validation}=metrics;
 $('result-rms').replaceChildren(
  row('四目整体',train.all_px,validation.all_px),
  ...s.cameras.map(c=>row(c.label,train.per_camera_px[c.id],validation.per_camera_px[c.id]))
 );
 for(const label of ['chassis','head']){
  const value=result.stereo_baselines_mm[label];
  $(label+'-baseline').textContent=Number.isFinite(value)?format(value)+' mm':'—';
 }
}
function draw(s){
 token=s.token||token;
 currentState=s;serverTime=s.server_time;clockReceipt=performance.now();
 $('start').textContent=s.alignment_before_capture?'自动就位并开始标定 →':'开始标定 →';
 $('manual-card').hidden=s.simulation_only||!!s.calibration_blocker;
 const manual=s.manual||{};
 $('manual-enable').disabled=!manual.available||manual.enabled;
 $('manual-enable').textContent=manual.ready?'键盘已就绪':manual.enabled?'正在连接底盘…':'启用键盘遥控';
 for(const el of document.querySelectorAll('[data-key]'))el.disabled=!manual.ready;
 $('manual-status').textContent=manual.error||(manual.ready?'按住移动，可组合；松键、空格或切走页面停止。':s.state==='preview'?'先启用键盘遥控，再按住移动。':'自动流程中禁用遥控；空格会终止本次标定。');
 if(!manual.ready)clearKeys();
 $('scene-card').hidden=!s.simulation_only;
 if(s.simulation_only){
  if(!$('scene-video').getAttribute('src'))$('scene-video').src='/video.mjpg?camera=scene';
  const v=s.scene_view||{};
  $('scene-phase').textContent=capturedStages.has(s.state)?(s.state==='fitting'?'采集完成，正在计算':'采集完成'):['cancelled','error'].includes(s.state)?'流程已停止':v.phase?('站位 '+v.station+' · '+v.phase):'准备场景';
 }
 document.querySelector('.mode').textContent=s.simulation_only?'仿真模式':'真机标定';
 document.querySelector('.video-tag').textContent=s.simulation_only?'SIMULATION':'HARDWARE';
 if(!s.simulation_only){document.querySelector('.simulation-note').textContent=s.calibration_blocker||(s.alignment_before_capture?'点击开始后，先根据棋盘自动对齐计划首站，再执行站位与关节采样。请保持标定板固定，并清空运动区域。':'点击开始后按计划采样。请保持标定板固定，并清空运动区域。');}
 $('group').textContent=s.group_label; $('filename').textContent=s.group+'_calibration.json';
 $('session').textContent='会话 '+s.session_id;
 if(first){
  for(const c of s.cameras){const option=document.createElement('option');option.value=c.id;option.textContent=c.label;$('camera').append(option);}
  $('camera').value=s.cameras.find(c=>c.id.startsWith('head'))?.id||s.cameras[0].id;changeCamera();first=false;
 }
 const stage=stages[s.state]||stages.starting;
 const preparingCapture=s.state==='capturing'&&!s.simulation_only&&!s.motion_phase&&s.captured===0;
 $('title').textContent=preparingCapture?'正在初始化采集':stage[1];
 $('instruction').textContent=s.calibration_blocker||s.motion_phase||(preparingCapture?'正在交接遥控并确认开始后的四路相机画面。':stage[2]);
 document.querySelectorAll('[data-step]').forEach(el=>{const n=Number(el.dataset.step);el.classList.toggle('active',n===stage[0]);el.classList.toggle('done',n<stage[0]);});
 showCameraStatus(s);
 document.querySelector('.video-wrap').classList.toggle('stale',!s.fresh&&s.state==='preview');
 $('start').disabled=!s.ready||busy;$('start').hidden=!['starting','preview'].includes(s.state);
 $('stop').hidden=!['capturing','fitting','cancelling'].includes(s.state);$('stop').disabled=s.state==='cancelling'||busy;
 $('download').hidden=s.state!=='complete';
 showResult(s);
 $('progress-area').hidden=!['capturing','fitting'].includes(s.state);
 $('progress').max=s.total;
 $('progress').value=capturedStages.has(s.state)?s.total:s.captured;
 $('progress-text').textContent=$('progress').value+' / '+s.total;
 const placing=['starting','preview'].includes(s.state);
 const readyCamera=c=>placing&&!s.alignment_before_capture?c.in_guide:c.detected;
 if(s.state==='preview'&&s.alignment_before_capture){$('title').textContent='确认四路棋盘可见';$('instruction').textContent='开始后自动对齐计划首站，再进行采样；标定板保持固定。';}
 const good=s.cameras.filter(c=>readyCamera(c)&&(s.fresh||capturedStages.has(s.state))).length;$('ready-count').textContent=good+' / 4';
 $('camera-list').replaceChildren(...s.cameras.map(c=>{
  const row=document.createElement('div');row.className='camera-row'+(readyCamera(c)&&s.fresh?' good':'');
  const name=document.createElement('span');name.className='name';name.append(document.createElement('i'),document.createTextNode(c.label));
  const check=document.createElement('span');check.className='check';check.textContent=s.fresh?(placing&&!s.alignment_before_capture?(reasons[c.reason]||'等待画面'):(c.detected?'已检测到完整板':reasons[c.reason]||'本帧未检测完整板')):(capturedStages.has(s.state)?'采集已结束':'等待新画面');row.append(name,check);return row;
 }));
 const checks=$('start-checks');
 const showChecks=s.start_checks&&(placing||s.start_check_stage==='before_motion'&&s.state==='capturing');
 checks.hidden=!showChecks;
 if(showChecks){
  const labels={standstill:'底盘与腰部停稳',exposure:'各路曝光与增益'};
  checks.replaceChildren(...Object.entries(s.start_checks).filter(([key])=>key in labels).map(([key,check])=>{
   const row=document.createElement('li');row.className=check.passed?'passed':'pending';
   const label=document.createElement('strong');label.textContent=labels[key];
   const detail=document.createElement('span');detail.textContent=check.reason;
   row.append(label,detail);return row;
  }));
 }
 const failedAlignment=s.state==='preview'&&s.fresh&&s.alignment_check?.passed===false;
 const banner=$('ready-banner');banner.className='notice'+(s.ready||s.state==='complete'?' ready':s.state==='error'||failedAlignment?' error':'');
 const readyNotice=s.start_checks?'停稳、手动曝光和棋盘检查通过。':s.alignment_check?.passed?'四路棋盘可见，底盘双目位姿检查通过。':'四路检查通过，可以开始标定。';
 const pendingCheck=s.start_checks&&Object.values(s.start_checks).some(check=>!check.passed);
 banner.textContent=s.calibration_blocker|| (s.state==='preview'?(s.ready?readyNotice:!s.fresh?'等待四路新画面，暂不能开始。':failedAlignment?'起点预检未通过 · '+s.alignment_check.reason:pendingCheck?'正在等待下方启动条件通过。':good===4?'完整棋盘可见，正在连续验证。':(s.alignment_before_capture?'请让完整棋盘在四路画面中连续可见。':'请让完整板面进入四路画面的引导框。')):s.state==='complete'?'已导出 '+s.result.filename:s.state==='error'?s.error:s.state==='fitting'?'正在计算，请稍候。':s.state==='capturing'?'仅采集所选相机组，标定板保持固定。':s.state==='cancelled'?'已停止，没有覆盖已有配置。':'只有四路画面均满足条件，才可以开始。');
 if(s.state==='review'){
  const result=s.result;
  banner.className=result.can_save?'notice ready':'notice error';
  banner.textContent=result.can_save?'质量验收通过，等待确认保存。':
   result.quality_error?.includes('quality acceptance')?'重投影质量未通过验收，各路 RMS 须低于 '+result.rms_limit_px+' px。':
   '标定质量未通过验收。'+(result.quality_error||'');
 }
 banner.hidden=s.state==='discarded';
}
async function refresh(){
 try{const r=await fetch('/api/state',{cache:'no-store'});if(!r.ok)throw new Error('连接失败');draw(await r.json());}
 catch(e){$('fresh').textContent='连接中断';$('start').disabled=true;$('save-result').disabled=true;$('discard-result').disabled=true;$('ready-banner').textContent='与服务连接中断，请检查终端中的运行状态。';document.querySelector('.video-wrap').classList.add('stale');}
 finally{setTimeout(refresh,500);}
}
async function command(path){
 if(busy)return;busy=true;$('start').disabled=true;$('save-result').disabled=true;$('discard-result').disabled=true;$('feedback').textContent='';
 try{const r=await fetch(path,{method:'POST',headers:{'X-Calibration-Token':token}});const s=await r.json();if(!r.ok)throw new Error(s.error||'操作失败');draw(s);}
 catch(e){$('feedback').textContent=e.message;}
 finally{busy=false;}
}
$('start').addEventListener('click',()=>{releaseKeys();command('/api/start');});
$('stop').addEventListener('click',()=>{clearKeys();command('/api/stop');});
$('save-result').addEventListener('click',()=>command('/api/result/save'));
$('discard-result').addEventListener('click',()=>command('/api/result/discard'));
const client=Array.from(crypto.getRandomValues(new Uint8Array(16)),x=>x.toString(16).padStart(2,'0')).join('');
const keys=new Set(), pointers=new Map();let sequence=0;
const mapping={KeyW:'w',KeyS:'s',KeyQ:'q',KeyE:'e',KeyA:'a',KeyD:'d',ArrowUp:'up',ArrowDown:'down',ArrowLeft:'left',ArrowRight:'right'};
const held=()=>new Set([...keys,...pointers.values()]);
function clearKeys(){keys.clear();pointers.clear();renderKeys();}
function renderKeys(){for(const el of document.querySelectorAll('[data-key]'))el.classList.toggle('active',held().has(el.dataset.key));}
async function manualSend(kind='manual',values=held()){
 if(!currentState?.manual?.ready)return;
 const seq=++sequence;
 try{
  const r=await fetch('/api/manual',{method:'POST',keepalive:true,headers:{'X-Calibration-Token':token,'Content-Type':'application/json'},body:JSON.stringify({kind,client,sequence:seq,keys:[...values],deadline:serverTime+(performance.now()-clockReceipt)/1000+.3})});
  const response=await r.json();if(!r.ok)throw new Error(response.error||'遥控失败');
 }catch(e){if(seq===sequence){clearKeys();$('feedback').textContent=e.message;}}
}
function releaseKeys(){const active=held().size;clearKeys();if(active)manualSend('manual',new Set());}
function stopKeys(){clearKeys();if(currentState?.state==='preview')manualSend('stop');else if(['capturing','fitting'].includes(currentState?.state))command('/api/stop');}
document.addEventListener('keydown',e=>{
 if(e.code==='Space'){
  const motionActive=['capturing','fitting'].includes(currentState?.state)||currentState?.manual?.enabled;
  if(!motionActive)return;
  e.preventDefault();if(!e.repeat)stopKeys();return;
 }
 const key=mapping[e.code];if(!key||['INPUT','SELECT','TEXTAREA'].includes(e.target?.tagName)||e.target?.isContentEditable)return;
 e.preventDefault();if(e.repeat||!currentState?.manual?.ready||performance.now()-clockReceipt>900)return;
 keys.add(key);renderKeys();manualSend();
});
document.addEventListener('keyup',e=>{const key=mapping[e.code];if(!keys.delete(key))return;e.preventDefault();renderKeys();manualSend();});
for(const el of document.querySelectorAll('[data-key]')){
 el.addEventListener('pointerdown',e=>{e.preventDefault();if(!currentState?.manual?.ready)return;el.setPointerCapture(e.pointerId);pointers.set(e.pointerId,el.dataset.key);renderKeys();manualSend();});
 const release=e=>{if(pointers.delete(e.pointerId)){renderKeys();manualSend();}};
 for(const event of ['pointerup','pointercancel','lostpointercapture'])el.addEventListener(event,release);
}
window.addEventListener('blur',releaseKeys);window.addEventListener('pagehide',releaseKeys);
document.addEventListener('visibilitychange',()=>{if(document.hidden)releaseKeys();});
document.addEventListener('focusin',e=>{if(['INPUT','SELECT','TEXTAREA'].includes(e.target?.tagName))releaseKeys();});
$('space-stop').onclick=stopKeys;$('manual-enable').onclick=()=>command('/api/manual/enable');
setInterval(()=>{if(!held().size)return;if(performance.now()-clockReceipt>900){releaseKeys();return;}manualSend();},60);
refresh();
