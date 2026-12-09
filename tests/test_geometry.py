import numpy as np
from src.edgedepth.geometry import backproject
from src.edgedepth.inference import display_map

def test_camera_backprojection():
    d=np.array([[0.,2.,0.],[2.,3.,np.nan],[0.,1.,0.]],dtype=np.float32)
    xyz,colors=backproject(d,np.zeros((3,3,3),dtype=np.uint8),10,10,1,1,stride=1)
    assert xyz.shape==(4,3)
    assert np.any(np.all(np.isclose(xyz,[0.,0.,3.]),axis=1))

def test_normalization():
    a=display_map(np.array([[1.,2.],[np.nan,3.]]))
    assert a[0,0]==0 and a[1,1]==255
