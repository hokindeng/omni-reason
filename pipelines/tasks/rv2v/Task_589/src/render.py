"""Fixed first-frame coordinate system for ankle-center reconstruction."""
import numpy as np
import cv2
NAME='reference_initialized_dance_footwork_top_view_reconstruction'
PROMPT=('Use the reference image to initialize the left and right ankle positions in the fixed top view. '
        'Reconstruct both ankle centers throughout the input dance video: blue for the left ankle and orange for the right. '
        'Keep the reference viewpoint, scale, and origin fixed. Show each ankle position and its trailing half-second path; '
        'preserve the input frame order and duration. The markers represent ankle centers, not foot orientation or contact.')
SCALE=.8 # pixels per source calibration unit, constant across all clips; never fit to future motion.
def screen_positions(points):
    xyz=np.asarray(points,float)
    if xyz.shape!=(120,4,3) or not np.isfinite(xyz).all():raise ValueError('expected finite 120x4x3 positions')
    origin=xyz[0,2:4][:,[0,2]].mean(0)
    q=xyz[:,2:4][:,:,[0,2]]-origin
    return np.stack([256+SCALE*q[...,0],300-SCALE*q[...,1]],-1)
def frame(positions,index,fps):
    canvas=np.full((512,512,3),248,np.uint8)
    for x in range(56,490,40):cv2.line(canvas,(x,90),(x,490),(226,231,233),1)
    for y in range(100,491,40):cv2.line(canvas,(24,y),(488,y),(226,231,233),1)
    cv2.putText(canvas,'FOOTWORK - FIXED TOP VIEW',(18,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(62,55,48),1,cv2.LINE_AA)
    cv2.putText(canvas,'Blue: left ankle   Orange: right ankle',(18,58),cv2.FONT_HERSHEY_SIMPLEX,.48,(62,55,48),1,cv2.LINE_AA)
    cv2.line(canvas,(18,76),(494,76),(205,210,215),1)
    for j,color in [(0,(225,110,25)),(1,(30,135,245))]:
        trail=np.rint(positions[max(0,index-round(.5*fps)+1):index+1,j]).astype(np.int32)
        if len(trail)>1:cv2.polylines(canvas,[trail],False,color,3,cv2.LINE_AA)
        cv2.circle(canvas,tuple(trail[-1]),11,color,-1,cv2.LINE_AA)
    return canvas
