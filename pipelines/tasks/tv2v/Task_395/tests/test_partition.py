import unittest
import numpy as np
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
spec=spec_from_file_location("inventory",ROOT/"scripts"/"build_inventory.py")
mod=module_from_spec(spec); spec.loader.exec_module(mod)
class PartitionTests(unittest.TestCase):
    def test_balanced_partition_no_drop(self):
        for n in range(24,1000):
            parts=mod.balanced_ranges(1,n,24,81)
            flat=[x for a,b in parts for x in range(a,b+1)]
            self.assertEqual(flat,list(range(1,n+1)))
            self.assertTrue(all(24<=b-a+1<=81 for a,b in parts))
    def test_roi_crop_is_even_and_contains_valid_pixels(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            image=Image.new("L",(9,7),0)
            for y in range(1,6):
                for x in range(2,7): image.putpixel((x,y),255)
            image.save(root/"ROI.bmp")
            spec=mod.roi_spec(root); x0,y0,x1,y1=spec["crop_box"]
            self.assertEqual((x1-x0)%2,0); self.assertEqual((y1-y0)%2,0)
            self.assertEqual(spec["roi_valid_pixels"],25)
    def test_roi_is_normalized_to_visible_frame_geometry(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            image=Image.new("L",(11,8),0)
            for y in range(1,7):
                for x in range(2,11): image.putpixel((x,y),255)
            image.save(root/"ROI.bmp")
            spec=mod.roi_spec(root,(10,8)); x0,y0,x1,y1=spec["crop_box"]
            self.assertLessEqual(x1,10); self.assertLessEqual(y1,8)
            self.assertEqual((x1-x0)%2,0); self.assertEqual((y1-y0)%2,0)
            self.assertGreater(spec["roi_valid_pixels"],0)
            self.assertLessEqual(spec["roi_valid_pixels"],spec["roi_bbox_pixels"])
    def test_numbered_rejects_empty_images(self):
        with TemporaryDirectory() as directory:
            root=Path(directory); (root/"mask000001.png").touch(); invalid=[]
            self.assertEqual(mod.numbered(root.glob("*"),invalid),{})
            self.assertEqual(len(invalid),1)
    def test_persistent_static_component_is_rejected_even_with_other_motion(self):
        masks=[]
        for offset in range(6):
            mask=np.zeros((40,40),dtype=bool)
            mask[25:33,4:12]=True
            mask[4:8,20+offset:24+offset]=True
            masks.append(mask)
        audit=mod.mask_sequence_stats(masks,sum(mask.size for mask in masks))
        self.assertEqual(audit["unsupported_static_component_count"],1)
    def test_component_that_moves_then_stops_is_supported(self):
        masks=[]
        for offset in (0,2,4,4,4,4):
            mask=np.zeros((40,40),dtype=bool)
            mask[20:28,4+offset:12+offset]=True
            masks.append(mask)
        audit=mod.mask_sequence_stats(masks,sum(mask.size for mask in masks))
        self.assertEqual(audit["unsupported_static_component_count"],0)
if __name__=="__main__": unittest.main()
