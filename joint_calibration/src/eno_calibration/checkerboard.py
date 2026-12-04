"""User-specified 800x600 board, 720x540 pattern, 60mm checker squares."""
import json
from pathlib import Path
import cv2,numpy as np
from .rectification import mei_project

FLAGS=cv2.CALIB_CB_EXHAUSTIVE|cv2.CALIB_CB_ACCURACY
MIN_CORNER_SPACING_P10_PX = 15.
MIN_INNER_CORNER_MARGIN_PX = 12.

SPEC={'type':'checkerboard','model':'QP12-800-60','board_width_m':.8,'board_height_m':.6,
      'pattern_width_m':.72,'pattern_height_m':.54,'square_size_m':.06,
      'square_columns':12,'square_rows':9,'inner_columns':11,'inner_rows':8,
      'assumptions':'centred plain checkerboard; top-left square black defines the board coordinate convention'}

def object_points():
    return np.array([[(col-5)*.06,(3.5-row)*.06,0.] for row in range(8) for col in range(11)])


def grid_image_quality(points, shape):
    """Measure spacing and image margin in the rectified acquisition pixels."""
    grid = np.asarray(points, dtype=float).reshape(8, 11, 2)
    horizontal = np.linalg.norm(np.diff(grid, axis=1), axis=2)
    vertical = np.linalg.norm(np.diff(grid, axis=0), axis=2)
    spacing = np.concatenate((horizontal.ravel(), vertical.ravel()))
    height, width = shape[:2]
    margin = min(grid.min(), ([width - 1, height - 1] - grid).min())
    return dict(spacing_p10_px=float(np.percentile(spacing, 10)), margin_px=float(margin))


def detect(gray):
    found,corners,meta=cv2.findChessboardCornersSBWithMeta(gray,(11,8),FLAGS)
    if not found:return None,{'reason':'complete_11x8_grid_not_detected'}
    points=corners.reshape(88,2)
    grid=np.array([[col,row] for row in range(8) for col in range(11)],np.float32)
    H,_=cv2.findHomography(grid,points,0)
    samples=cv2.perspectiveTransform(np.array([[[-.5,-.5],[10.5,7.5]]],np.float32),H)[0]
    if any(not(2<x<gray.shape[1]-2 and 2<y<gray.shape[0]-2) for x,y in samples):
        return None,{'reason':'corner_colour_sample_outside_image'}
    brightness=[float(cv2.getRectSubPix(gray,(3,3),(float(x),float(y))).mean()) for x,y in samples]
    reversed_order=brightness[0]>brightness[1]
    if abs(brightness[0]-brightness[1])<20:
        return None,{'reason':'ambiguous_black_white_orientation','corner_brightness':brightness}
    if reversed_order:points=points[::-1].copy()
    return points,{'reason':'accepted','reversed_order':reversed_order,'corner_brightness':brightness}


def native_corners(image, rectified_points, rectified_K, intrinsics):
    """Redetect on the native checkerboard ROI, using rectified points to order it."""
    if intrinsics['model'] != 'mei':
        return None
    if image.shape[1::-1] != (intrinsics['width'], intrinsics['height']):
        raise ValueError('Native image dimensions differ from intrinsics')
    K = np.asarray(rectified_K)
    rectified_points = np.asarray(rectified_points)
    rays = np.column_stack(((rectified_points-K[:2,2])/K.diagonal()[:2], np.ones(len(rectified_points))))
    approx = mei_project(rays, np.asarray(intrinsics['K']), intrinsics['D'], intrinsics['xi'])
    lo = np.maximum(np.floor(approx.min(axis=0)).astype(int)-32, 0)
    hi = np.minimum(np.ceil(approx.max(axis=0)).astype(int)+33, image.shape[1::-1])
    if min(hi-lo) < 20:
        return None
    roi = image[lo[1]:hi[1], lo[0]:hi[0]]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    found, corners = cv2.findChessboardCornersSB(gray, (11, 8), cv2.CALIB_CB_ACCURACY)
    if not found:
        return None
    pixels = corners.reshape(-1, 2) + lo
    orders = (pixels, pixels[::-1])
    errors = [np.sqrt(np.mean(np.sum((ordered-approx)**2, axis=1))) for ordered in orders]
    index = int(np.argmin(errors))
    return orders[index] if errors[index] < 4. else None


def check_pixel_convention():
    image=np.full((600,800),255,np.uint8)
    for row in range(9):
        for col in range(12):
            if (row+col)%2==0:image[30+row*60:30+(row+1)*60,40+col*60:40+(col+1)*60]=0
    expected=np.array([[100+col*60-.5,90+row*60-.5] for row in range(8) for col in range(11)])
    checks=[]
    for angle in range(4):
        if angle:
            image=cv2.rotate(image,cv2.ROTATE_90_CLOCKWISE)
            old_height,old_width=image.shape[1],image.shape[0]
            expected=np.column_stack((old_height-1-expected[:,1],expected[:,0]))
        points,meta=detect(image)
        if points is None:raise AssertionError(meta)
        error=np.linalg.norm(points-expected,axis=1)
        checks.append({'rotation_deg':angle*90,'rms_px':float(np.sqrt(np.mean(error**2))),'max_px':float(error.max()),'orientation':meta})
        if error.max()>.3:raise AssertionError(f'Corner order/pixel convention mismatch: {checks[-1]}')
    return checks

if __name__=='__main__':
    checks=check_pixel_convention()
    Path(__file__).with_name('pattern_checks.json').write_text(json.dumps({'spec':SPEC,'passed':True,'checks':checks},indent=2))
    print(json.dumps(checks,indent=2))
