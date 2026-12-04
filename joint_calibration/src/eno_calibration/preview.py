"""Board placement assessment and bounded latest-frame preview publication."""
import json
from pathlib import Path
import time

import cv2
import numpy as np
from .live_preview import push




def board_status(record, shape, config):
    height, width = shape[:2]
    if not record['accepted']:
        reason = record.get('reason')
        if reason not in ('board_too_small', 'corner_margin_too_small'):
            reason = 'board_not_detected'
        return dict(detected=False, in_guide=False, reason=reason), None
    obj = np.asarray(record['object_points'], np.float64)
    pixels = np.asarray(record['pixels'], np.float64)
    H, _ = cv2.findHomography(obj[:, :2], pixels, 0)
    if H is None:
        return dict(detected=False, in_guide=False, reason='board_projection_failed'), None
    boundary = np.array([[[-.4, .3], [.4, .3], [.4, -.3], [-.4, -.3]]], np.float64)
    outline = cv2.perspectiveTransform(boundary, H)[0]
    if not np.isfinite(outline).all():
        return dict(detected=False, in_guide=False, reason='board_projection_failed'), None
    x0, y0, x1, y1 = config['guide_bounds']
    inside = bool(np.all(outline >= [x0*width, y0*height]) and np.all(outline <= [x1*width, y1*height]))
    large = bool(np.ptp(outline[:, 0]) >= config['minimum_board_width_fraction']*width)
    return dict(detected=True, in_guide=inside and large,
                reason='ready' if inside and large else 'move_into_guide' if not inside else 'board_too_small'), outline


class Publisher:
    def __init__(self, destination, config, preview):
        self.destination = destination
        self.destination.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.preview = preview
        self.streak = 0
        self.sequence = 0
        self.start_check = None

    def publish(self, record, images, count, total):
        status = {};encoded_images = {}
        for name, raw in images.items():
            camera_config = dict(self.config)
            mount = 'chassis' if name.startswith('chassis') else 'head'
            camera_config['guide_bounds'] = self.config.get('guide_bounds_by_camera', {}).get(
                name, self.config.get('guide_bounds_by_mount', {}).get(mount, self.config['guide_bounds']))
            item, outline = board_status(record['cameras'][name], raw.shape, camera_config)
            status[name] = item
            if self.config.get('separate_live_video',False):continue
            height, width = raw.shape[:2]
            scale = min(1, 960/width)
            preview = cv2.resize(raw, (round(width*scale), round(height*scale)))
            h, w = preview.shape[:2]
            x0, y0, x1, y1 = camera_config['guide_bounds']
            colour = (90, 205, 60) if item['in_guide'] else (40, 175, 245)
            cv2.rectangle(preview, (round(x0*w), round(y0*h)), (round(x1*w), round(y1*h)), colour, 2)
            if outline is not None:
                cv2.polylines(preview, [np.round(outline*scale).astype(np.int32)], True, (230, 195, 70), 2)
            ok, encoded = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise RuntimeError('Cannot encode video frame')
            encoded_images[name]=encoded.tobytes()
        readiness='detected' if self.config.get('alignment_before_capture',False) else 'in_guide'
        all_ready = len(status) == 4 and all(s[readiness] for s in status.values())
        alignment_check = None
        if self.preview and self.start_check is not None and all_ready:
            alignment_check = self.start_check(record)
            all_ready = alignment_check['passed']
        self.streak = self.streak+1 if all_ready else 0
        self.sequence += 1
        push(self.destination,'frame',dict(
            timestamp=time.monotonic(), sequence=self.sequence, cameras=status,
            placement_ready=self.streak >= self.config['stable_frames'],
            stable_frames=self.streak, captured=0 if self.preview else count,
            total=total, preview=self.preview, frame_id=record['id'], alignment_check=alignment_check,
            frame_read_timing=record.get('frame_read_timing'),
        ),encoded_images)
