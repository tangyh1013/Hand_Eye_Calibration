const element = (id) => document.getElementById(id);
const save = element('save');
const finish = element('finish');
const notice = element('ready-banner');
const cameraStatus = document.querySelectorAll('[data-camera]');
let state;
let busy = false;

function draw() {
    if (!state) return;
    const stopped = ['complete', 'cancelled', 'error'].includes(state.state);
    save.disabled = busy || !state.ready;
    finish.disabled = busy || stopped;
    element('count').textContent = state.automatic ? `已保存 ${state.captured} / ${state.total} 组` : `已保存 ${state.captured} 组`;
    if (state.automatic) {
        save.textContent = '开始自动拍摄';
        finish.textContent = '停止采集';
        element('instruction').textContent = '底盘与大板固定，机器人先在 pose2。确认腰部运动范围内无障碍。';
    }
    element('output').textContent = state.output;
    notice.className = 'notice' + (state.error ? ' error' : state.ready || state.state === 'complete' ? ' ready' : '');
    notice.textContent = state.error || (
        state.state === 'complete' ? '采集已结束，图片和记录已保存。' :
        state.state === 'cancelled' ? '已停止，已采集的样本保留。' :
        state.state === 'capturing' ? `自动采集进行中 ${state.current_pose || ''}` :
        state.ready ? (state.automatic ? '两路曝光和增益已锁定，可以开始。' : '两路都检测到完整棋盘，可以保存。') :
        state.automatic && state.fresh && !state.exposure_locked ? '等待两路完整棋盘和曝光锁定。' :
        state.fresh ? '等待两路画面中的完整棋盘或下一组画面。' : '等待两路相机画面。'
    );
    for (const item of cameraStatus) {
        const camera = state.cameras.find((entry) => entry.id === item.dataset.camera);
        item.textContent = !state.fresh ? '等待画面' : camera && camera.detected ? '棋盘完整' : '等待完整棋盘';
    }
}

async function poll() {
    try {
        if (!busy) {
            const response = await fetch('/api/state');
            if (!response.ok) throw new Error('无法读取采集状态');
            const next = await response.json();
            if (!busy) {
                state = next;
                draw();
            }
        }
    } catch (error) {
        notice.textContent = error.message;
        save.disabled = true;
        finish.disabled = true;
    } finally {
        window.setTimeout(poll, 400);
    }
}

async function command(path) {
    if (busy || !state || !state.token) return;
    busy = true;
    draw();
    element('feedback').textContent = '';
    try {
        const response = await fetch(path, {
            method: 'POST',
            headers: {'X-Calibration-Token': state.token},
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error);
        state = {...data, token: state.token};
    } catch (error) {
        element('feedback').textContent = error.message;
    } finally {
        busy = false;
        draw();
    }
}

save.addEventListener('click', () => command('/api/start'));
finish.addEventListener('click', () => command('/api/stop'));
poll();
