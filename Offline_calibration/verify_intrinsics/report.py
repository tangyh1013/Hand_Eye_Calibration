"""Static inspection figures and machine-readable fixed-intrinsics results."""

import csv
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


def perspective_preview(camera, image, hfov_deg=110):
    """Inverse-remap to a virtual pinhole; original images remain untouched."""
    width,height=camera.image_size
    focal=width/(2*np.tan(np.deg2rad(hfov_deg)/2))
    K=np.array([[focal,0,(width-1)/2],[0,focal,(height-1)/2],[0,0,1]])
    u,v=np.meshgrid(np.arange(width),np.arange(height))
    rays=np.stack(((u-K[0,2])/focal,(v-K[1,2])/focal,np.ones_like(u)),axis=-1)
    source=camera.project_rays(rays).astype(np.float32)
    return cv2.remap(image,source[...,0],source[...,1],cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT),K


def overlays(dataset, output, rows, cameras, selection):
    fig,axes=plt.subplots(2,3,figsize=(17,9),layout='constrained')
    selections={}
    for rowidx,(name,camera) in enumerate(cameras.items()):
        valid=[r for r in rows if r['camera_id']==name and r.get('pose_valid')]
        if not valid:
            for ax in axes[rowidx]:ax.set_axis_off()
            continue
        ordered=sorted(valid,key=lambda r:r['holdout_rms_px'])
        row=ordered[len(ordered)//2] if selection=='median' else ordered[-1]
        selections[name]=row['id']
        image=cv2.cvtColor(cv2.imread(str(Path(dataset)/row['image'])),cv2.COLOR_BGR2RGB)
        observed=np.asarray(row['corners_xy_px']); predicted=np.asarray(row['predicted_xy_px'])
        side='LEFT' if name.endswith('left') else 'RIGHT'
        axes[rowidx,0].imshow(image)
        axes[rowidx,0].set_title(f"{side} | image {row['id']} ({row['use']})\nNative capture, 1632 x 1264")
        x0,y0=np.maximum(0,np.floor(observed.min(0)-22).astype(int))
        x1,y1=np.minimum(camera.image_size,np.ceil(observed.max(0)+22).astype(int))
        ax=axes[rowidx,1];ax.imshow(image[y0:y1,x0:x1],extent=(x0,x1,y1,y0))
        ax.scatter(*observed.T,s=22,facecolors='none',edgecolors='#08b348',label='Detected')
        ax.scatter(*predicted.T,s=20,c='#ed2839',marker='+',label='Fixed Mei projection')
        delta=(predicted-observed)*20
        ax.quiver(*observed.T,*delta.T,angles='xy',scale_units='xy',scale=1,color='#ffb000',width=.005)
        ax.set_xlim(x0,x1);ax.set_ylim(y1,y0)
        ax.set_title(f"Reprojection {row['rms_px']:.3f} px | held-out {row['holdout_rms_px']:.3f} px\nResidual arrows x20 for visibility")
        ax.legend(loc='lower right',fontsize=8)
        corrected,K=perspective_preview(camera,image)
        axes[rowidx,2].imshow(corrected)
        axes[rowidx,2].set_title('Mei -> virtual pinhole, HFOV 110 deg\nPreview only; narrower field, no intrinsic refit')
        for ax in axes[rowidx]:ax.set_axis_off()
        if selection=='median':
            if not cv2.imwrite(str(output/f'{name}_undistorted_preview.png'),cv2.cvtColor(corrected,cv2.COLOR_RGB2BGR)):
                raise OSError('Could not write perspective preview')
            np.savetxt(output/f'{name}_preview_K.txt',K,fmt='%.10f')
    fig.suptitle(f'Factory intrinsics verification | {selection} per-camera held-out RMS view',fontsize=17)
    fig.savefig(output/f'overlay_{selection}.png',dpi=130)
    plt.close(fig)
    return selections


def residual_figure(output,summary,rows,cameras):
    valid=[r for r in rows if r.get('pose_valid')]
    if not valid:return
    vmax=max(.25,float(np.percentile([x for r in valid for x in r['errors_px']],99)))
    fig,axes=plt.subplots(2,2,figsize=(14,9.5),layout='constrained')
    for col,(name,camera) in enumerate(cameras.items()):
        selected=[r for r in rows if r['camera_id']==name]
        good=[r for r in selected if r.get('pose_valid')]
        stats=summary['cameras'][name]
        if not good:continue
        pixels=np.concatenate([r['corners_xy_px'] for r in good]);errors=np.concatenate([r['errors_px'] for r in good])
        ax=axes[0,col];ax.set_facecolor('#eeeeee')
        scatter=ax.scatter(*pixels.T,c=errors,cmap='viridis',norm=Normalize(0,vmax),s=3,rasterized=True)
        ax.set_xlim(0,camera.image_size[0]);ax.set_ylim(camera.image_size[1],0);ax.set_aspect('equal')
        ax.set_xlabel('Native u (px)');ax.set_ylabel('Native v (px)')
        ax.set_title(f"{name.replace('head_forward_','').upper()} | {len(good)}/{len(selected)} images evaluated\nAll evaluated corner-hull union: {stats['all_corner_hull_union_percent']:.2f}% of image")
        fig.colorbar(scatter,ax=ax,label='Reprojection error (px)',shrink=.8,extend='max')
        ax=axes[1,col]
        for key,label,color in [('rms_px','All-corner pose fit','#1b9e77'),('holdout_rms_px','44 held-out corners','#dd7830')]:
            ax.plot(np.arange(1,len(selected)+1),[r.get(key,np.nan) for r in selected],'.-',color=color,lw=1,label=label)
        for i,r in enumerate(selected,1):
            if not r.get('pose_valid'):ax.axvspan(i-.4,i+.4,color='#ee7788',alpha=.3)
            elif r['use']=='validation':ax.scatter(i,r['holdout_rms_px'],s=40,facecolors='none',edgecolors='black')
        ax.set_xlabel('Capture sequence (pink: not evaluated; ring: validation view)');ax.set_ylabel('2D RMS (px)')
        ax.set_title(f"Aggregate RMS: {stats['reprojection']['rms_px']:.3f} px\nHeld-out-corner RMS: {stats['heldout_corners']['rms_px']:.3f} px")
        ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('EEPROM K / D / xi fixed | Original pixels | No outlier removal',fontsize=17)
    fig.savefig(output/'verification_summary.png',dpi=145);plt.close(fig)


def failure_figure(dataset,output,rows):
    failures=[r for r in rows if not r.get('pose_valid')]
    if not failures:return
    columns=4;nrows=(len(failures)+columns-1)//columns
    fig,axes=plt.subplots(nrows,columns,figsize=(14,3*nrows),squeeze=False,layout='constrained')
    for ax in axes.ravel():ax.set_axis_off()
    for ax,row in zip(axes.ravel(),failures):
        image=cv2.imread(str(Path(dataset)/row['image']))
        ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        side=row['camera_id'].replace('head_forward_','')
        ax.set_title(f"{side} / {row['id']} / {row['use']}\n"+('No complete 11x8 corner grid' if not row['detected'] else 'Pose failed'),fontsize=10)
    fig.suptitle('Not evaluated: retained in detection/failure counts',fontsize=15)
    fig.savefig(output/'not_evaluated.png',dpi=110);plt.close(fig)


def write_reports(dataset,output,summary,rows,cameras):
    output=Path(output)
    fields=['camera_id','id','use','detected','pose_valid','rms_px','holdout_rms_px']
    with (output/'per_image.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for row in rows:writer.writerow({k:row.get(k) for k in fields})
    residual_figure(output,summary,rows,cameras)
    selections={key:overlays(dataset,output,rows,cameras,key) for key in ('median','worst')}
    failure_figure(dataset,output,rows)
    lines=['# EEPROM 头部相机内参验证','',f"数据集：`{summary['dataset']}`",'',
        '模型为 Mei，固定 EEPROM K、xi、D=[k1,k2,p1,p2]，不重新标定内参。每幅图仅估计六自由度标定板位姿。',
        '重投影统计使用全部检测角点；另用 44 个交错角点估计位姿，独立计算剩余 44 个角点误差。没有根据误差剔除图片或角点。',
        '指标是二维欧氏像素误差；这里的结果是图像几何一致性检查，不是独立测量得到的三维精度或全视场认证。','',
        '| 相机 | 检测/保存 | 全角点 RMS(px) | 留出角点 RMS(px) | 留出角点 P95(px) | 全部成功图覆盖率 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,s in summary['cameras'].items():
        if s['evaluated_images']:
            lines.append(f"| {name} | {s['detected_images']}/{s['saved_images']} | {s['reprojection']['rms_px']:.6f} | {s['heldout_corners']['rms_px']:.6f} | {s['heldout_corners']['p95_px']:.6f} | {s['all_corner_hull_union_percent']:.2f}% |")
    for name,s in summary['cameras'].items():
        lines+=['',f"## {name}",'',f"K = `{s['K']}`",f"xi = `{s['xi']}`",f"D (k1,k2,p1,p2) = `{s['D']}`",f"检测失败：`{s['detection_failed_ids']}`；位姿失败：`{s['pose_failed_ids']}`。",'']
    lines += ['## 图像说明','',
        '- `verification_summary.png`：原生像素位置上的残差，以及按采集顺序的误差。灰色未观测区域不代表已验证。',
        f'- `overlay_median.png` / `overlay_worst.png`：按各相机留出误差选中位数与最差图，不只展示最好的一张。选择：`{selections}`。',
        '- 绿色空心圈为检测角点，红色加号为固定内参预测点；黄色误差箭头仅显示时放大 20 倍。',
        '- 去畸变图使用 110° 水平视场的虚拟针孔投影，视场会裁窄；仅用于观察，原始 PNG 未修改。虚拟 K 另存于 `*_preview_K.txt`。',
        '- `not_evaluated.png` 保留未完成角点检测或位姿求解的图片缩略图。',
        '- `intrinsics.json` 是 EEPROM 内参精确值；`summary.json`、`per_image.csv`、`per_image.jsonl` 保存完整数值、位姿、角点与误差。','',
        'Mei 模型参考：[OpenCV omnidir](https://docs.opencv.org/4.x/d3/ddc/group__ccalib.html)。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
