"""Measured-FK validation figures; no per-frame adjustment of predicted pixels."""

import csv
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from Offline_calibration.head_camera_extrinsics.solver import EYES


def overlay(dataset,output,records,selection):
    fig,axes=plt.subplots(2,2,figsize=(13,10),layout='constrained')
    for index,eye in enumerate(EYES):
        ordered=sorted((r for r in records if r['camera_id']==eye and r['use']=='validation'),
                       key=lambda r:r['rms_px'])
        row=ordered[-1] if selection=='worst' else ordered[len(ordered)//2]
        image=cv2.cvtColor(cv2.imread(str(Path(dataset)/row['image'])),cv2.COLOR_BGR2RGB)
        observed=np.array(row['observed_corners_px']);predicted=np.array(row['predicted_corners_px'])
        side=eye.replace('head_forward_','').upper()
        axes[index,0].imshow(image)
        axes[index,0].scatter(*observed.T,s=4,c='#00cb5e')
        axes[index,0].scatter(*predicted.T,s=8,c='#ff2538',marker='+')
        axes[index,0].set_title(f"{side} | held-out {row['id']} | native 1632 x 1264\n"
                               'Frozen extrinsics + measured joint positions')
        all_points=np.concatenate([observed,predicted])
        x0,y0=np.maximum(0,np.floor(all_points.min(0)-22).astype(int))
        x1,y1=np.minimum([image.shape[1],image.shape[0]],np.ceil(all_points.max(0)+22).astype(int))
        ax=axes[index,1]
        ax.imshow(image[y0:y1,x0:x1],extent=(x0,x1,y1,y0))
        ax.scatter(*observed.T,s=23,facecolors='none',edgecolors='#00bd51',label='Detected')
        ax.scatter(*predicted.T,s=30,c='#ff2538',marker='+',label='Predicted from joints')
        for a,b in zip(observed,predicted):ax.plot([a[0],b[0]],[a[1],b[1]],c='#ffb000',lw=.8)
        ax.set_xlim(x0,x1);ax.set_ylim(y1,y0)
        ax.set_title(f"RMS {row['rms_px']:.3f} px | centre difference {row['board_center_error_mm']:.3f} mm\n"
                     'Residual segments at actual pixel scale (not amplified)')
        ax.legend(fontsize=9,loc='lower right')
        for ax in axes[index]:ax.set_axis_off()
    fig.suptitle(f'Head extrinsics | {selection} held-out view per camera | no image pose refit',fontsize=15)
    fig.savefig(output/f'validation_overlay_{selection}.png',dpi=145)
    plt.close(fig)


def validation_plot(output,summary,records):
    validation=[r for r in records if r['use']=='validation']
    max_error=max(np.percentile([v for r in validation for v in r['pixel_errors_px']],99),1.)
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for col,eye in enumerate(EYES):
        rows=[r for r in validation if r['camera_id']==eye]
        stats=summary['cameras'][eye]['validation']
        points=np.concatenate([r['observed_corners_px'] for r in rows])
        errors=np.concatenate([r['pixel_errors_px'] for r in rows])
        ax=axes[0,col];ax.set_facecolor('#eeeeee')
        sc=ax.scatter(*points.T,c=errors,s=9,cmap='viridis',norm=Normalize(0,max_error))
        ax.set(xlim=(0,1632),ylim=(1264,0),xlabel='Native u (px)',ylabel='Native v (px)')
        ax.set_aspect('equal')
        ax.set_title(f"{eye.replace('head_forward_','').upper()} | held-out {len(rows)}/{stats['saved_images']} views\n"
                     f"RMS {stats['pixel_error']['rms_px']:.3f} px | P95 {stats['pixel_error']['p95_px']:.3f} px")
        fig.colorbar(sc,ax=ax,label='Pixel prediction error',extend='max',shrink=.8)
        missing=[r for r in summary['excluded_observations'] if r['camera_id']==eye and r['use']=='validation']
        all_ids=sorted([r['id'] for r in rows]+[r['id'] for r in missing])
        by_id={r['id']:r for r in rows}
        ax=axes[1,col]
        for i,sample_id in enumerate(all_ids):
            if sample_id in by_id:
                value=by_id[sample_id]['rms_px'];ax.bar(i,value,color='#36a9a1')
                ax.text(i,value,f'{value:.2f}',ha='center',va='bottom',fontsize=8)
            else:
                ax.axvspan(i-.4,i+.4,color='#e5929e',alpha=.4)
                ax.text(i,0,'N/A',ha='center',va='bottom',fontsize=9)
        ax.set_xticks(range(len(all_ids)),all_ids)
        ax.set_xlabel('Reserved validation capture ID (N/A: no full corner grid)')
        ax.set_ylabel('Per-image 2D RMS (px)');ax.grid(axis='y',alpha=.2)
        ax.margins(y=.18)
        ax.set_title(f"Board-centre consistency RMS: {stats['board_center_consistency']['rms']:.3f} mm\n"
                     'Image PnP vs measured FK; not external 3D ground truth')
    fig.suptitle('Validation only | K / D / xi / camera transforms / board mount all frozen',fontsize=16)
    fig.savefig(output/'validation_summary.png',dpi=145);plt.close(fig)


def stereo_overlay(dataset,output,check):
    fig,axes=plt.subplots(1,2,figsize=(12,6),layout='constrained')
    for ax,eye in zip(axes,EYES):
        row=max((r for r in check['per_image'] if r['camera_id']==eye and r['use']=='validation'),
                key=lambda r:r['calibrated_rms_px'])
        image=cv2.cvtColor(cv2.imread(str(Path(dataset)/row['image'])),cv2.COLOR_BGR2RGB)
        sets=[np.array(row[key]) for key in ('observed_corners_px','calibrated_predicted_corners_px','factory_predicted_corners_px')]
        points=np.concatenate(sets)
        x0,y0=np.maximum(0,np.floor(points.min(0)-20).astype(int))
        x1,y1=np.minimum([image.shape[1],image.shape[0]],np.ceil(points.max(0)+20).astype(int))
        ax.imshow(image[y0:y1,x0:x1],extent=(x0,x1,y1,y0))
        for pixels,color,marker,label in zip(sets,['#08bd51','#ff2538','#cf40e9'],['o','+','x'],
                ['Observed','Calibrated relative pose','EEPROM relative pose']):
            ax.scatter(*pixels.T,s=23,c=color,marker=marker,label=label)
        ax.set_xlim(x0,x1);ax.set_ylim(y1,y0);ax.set_axis_off();ax.legend(fontsize=8,loc='lower right')
        ax.set_title(f"Predict {eye.replace('head_forward_','').upper()} image {row['id']} from the other eye\n"
                     f"Calibrated {row['calibrated_rms_px']:.3f} px | EEPROM {row['factory_rms_px']:.3f} px")
    fig.suptitle('Cross-eye validation | image poses only, no robot FK | actual pixel scale',fontsize=15)
    fig.savefig(output/'stereo_crosscheck.png',dpi=145);plt.close(fig)


def write_reports(dataset,output,solution,summary,records,stereo_images=None):
    output=Path(output)
    fields=['id','camera_id','use','rms_px','intrinsic_only_rms_px','board_center_error_mm',
            'board_rotation_error_deg','maximum_right_joint_speed_rad_s','corner_order_variant']
    with (output/'per_image.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for row in records:writer.writerow({k:row[k] for k in fields})
    validation_plot(output,summary,records)
    for selection in ('median','worst'):overlay(dataset,output,records,selection)
    if stereo_images is not None:stereo_overlay(dataset,output,stereo_images)
    for eye in EYES:
        np.savetxt(output/f'T_body_face_{eye}.txt',solution['cameras'][eye]['T_body_face_camera'],fmt='%.12f')
    np.savetxt(output/'T_r_wrist_board.txt',solution['T_r_wrist_board'],fmt='%.12f')
    lines=['# 头部相机外参标定与留出验证','',f"数据集：`{solution['dataset']}`。",'',
        '参考系是躯干 `body_face`，末端是 `r_wrist`。`T_A_B` 把 B 中的坐标变换到 A，平移单位米。',
        '固定 EEPROM Mei 内参，从采集 URDF 和每目曝光时配对的实测关节位置重新计算腕部 FK。',
        '同时估计左右 `T_body_face_camera` 和共享的 `T_r_wrist_board`；不拟合关节零位，不使用腰部数据。',
        '仅原始 fit 组参与参数估计，原始 validation 组保持留出。所有检测到的角点保留，损失为普通最小二乘。',
        '初始化用图像与机器人板中心轨迹，不使用仿真相机位姿、仿真安装值或 EEPROM 双目外参作为拟合约束。','',
        '| 相机 | 分组 | 有效/保存 | 像素 RMS | 像素 P95 | 板中心一致性 RMS (mm) | 姿态一致性 RMS (deg) |',
        '|---|---|---:|---:|---:|---:|---:|']
    for eye in EYES:
        for use in ('fit','validation'):
            s=summary['cameras'][eye][use]
            lines.append(f"| {eye} | {use} | {s['evaluated_images']}/{s['saved_images']} | "
                         f"{s['pixel_error']['rms_px']:.6f} | {s['pixel_error']['p95_px']:.6f} | "
                         f"{s['board_center_consistency']['rms']:.6f} | {s['board_rotation_consistency']['rms']:.6f} |")
    lines+=['','验证像素直接由 `inverse(T_body_face_camera) @ FK(q_measured) @ T_r_wrist_board` 投影得到；',
            '不对验证图重新优化相机、安装关系或连续板位姿。无编码棋盘允许四种离散角点编号方向，逐图选择并记录。',
            '板中心/姿态一致性使用图像 PnP 作为对照，只是几何一致性指标，不是外部测量给出的绝对三维精度。','',
            '## 外参矩阵','']
    for name,matrix in [(e,solution['cameras'][e]['T_body_face_camera']) for e in EYES]+[('T_r_wrist_board',solution['T_r_wrist_board'])]:
        lines += [name,'','```text',np.array2string(np.array(matrix),precision=9,suppress_small=True),'```','']
    stereo=summary['stereo'];difference=stereo['difference_from_factory']
    lines+=['## 双目独立对照','',
        f"拟合双目基线 {stereo['baseline_mm']:.6f} mm，EEPROM 基线 {stereo['factory_baseline_mm']:.6f} mm。",
        f"相对变换平移差 {difference['translation_mm']:.6f} mm，旋转差 {difference['rotation_deg']:.6f}°。",
        'EEPROM 双目相对位姿没有参与拟合；此项是额外交叉检查。','']
    if stereo_images is not None:
        for eye in EYES:
            s=stereo_images['statistics'][eye]['validation']
            lines.append(f"用另一目的图像板位姿预测 `{eye}` 的 {s['paired_images']} 张留出图："
                         f"本次相对外参 RMS {s['calibrated']['rms_px']:.6f} px，"
                         f"EEPROM 相对外参 RMS {s['factory']['rms_px']:.6f} px。")
        lines+=['该检查不使用机器人 FK 或安装变换，假设停留期间双目曝光间板位不变；实际曝光差存于 JSON。',
                '若 EEPROM 相对外参与实拍不一致，需进一步核对 EEPROM 写入/旋转约定或模组装配变化；本结果不擅自修改或反转 EEPROM 数值。',
                '`stereo_image_validation.json` 和 `stereo_crosscheck.png` 保存完整对照数据与图。','']
    lines += [
        '## 适用范围与产物','',
        '- 外参对应本次机器人 URDF、编码器零位和固定头部状态；机器人运动学、结构变形、时序和板的刚性都会进入残差。',
        '- 未观测的图像区域和绝对空间精度没有在本次数据中被验证；没有预设应用精度阈值，因此不输出笼统的合格认证。',
        '- `extrinsics.json`：完整外参、内参、安装变换、求解诊断和输入/源码哈希。',
        '- `validation_summary.json`、`per_image.csv/jsonl`：统计、逐图原始/预测像素、关节位置、板位姿及残差。',
        '- `validation_summary.png`：仅留出图的空间误差与逐图误差。',
        '- `validation_overlay_median.png` / `validation_overlay_worst.png`：按留出图 RMS 选中位和最差图；绿色检测点、红色关节预测点、黄色原尺度误差线。',
        f"- 未能检测的图片：`{[(r['camera_id'],r['id']) for r in summary['excluded_observations']]}`。",'',
        '坐标约定参考：[OpenCV hand-eye calibration](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
