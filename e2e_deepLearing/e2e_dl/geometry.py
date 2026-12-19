import cv2
import numpy as np


def build_homography(cfg, frame_w, frame_h):
    src = np.float32(cfg.src_points) * np.float32([frame_w, frame_h])
    dst = np.float32(cfg.dst_points) * np.float32(cfg.out_size)
    return cv2.getPerspectiveTransform(src, dst).astype(np.float32)


def warp(frame_bgr, M, out_size=(160, 120)):
    return cv2.warpPerspective(frame_bgr, M, (int(out_size[0]), int(out_size[1])),
                               flags=cv2.INTER_LINEAR)
