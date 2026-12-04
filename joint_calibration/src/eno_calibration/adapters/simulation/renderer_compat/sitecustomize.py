"""Loaded only in the SDK simulation process and its navigation renderers."""
import cv2


if not hasattr(cv2, 'undistortPointsIter'):
    def undistort_points_iter(src, camera_matrix, distortion, rotation, projection, criteria):
        return cv2.undistortPoints(src, camera_matrix, distortion, R=rotation,
                                   P=projection, criteria=criteria)

    cv2.undistortPointsIter = undistort_points_iter
