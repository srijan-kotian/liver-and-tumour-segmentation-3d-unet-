import nibabel as nib
import h5py
import numpy as np
import os

def convert_nii_to_h5(nii_path, label_path, h5_path):
    try:
        # Load the original NIfTI data
        img_obj = nib.load(nii_path)
        lbl_obj = nib.load(label_path)
        
        # Keep raw as float32 and force labels to exact integers (0, 1, 2)
        img_data = img_obj.get_fdata().astype(np.float32)
        lbl_data = np.asanyarray(lbl_obj.dataobj).astype(np.int64)
        
        with h5py.File(h5_path, 'w') as f:
            # Use compression and chunking so your Lazy Loader works perfectly
            f.create_dataset('raw', data=img_data, compression="gzip", chunks=True)
            f.create_dataset('label', data=lbl_data, compression="gzip", chunks=True)
            
        print(f"✅ Created: {os.path.basename(h5_path)}")
    except Exception as e:
        print(f"❌ Error with {nii_path}: {str(e)}")

if __name__ == '__main__':
    import sys
    convert_nii_to_h5(sys.argv[1], sys.argv[2], sys.argv[3])
