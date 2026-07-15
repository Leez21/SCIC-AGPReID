import os
import os.path as osp
import glob
from .bases import BaseImageDataset

class Cargo(BaseImageDataset):
    
    dataset_dir = 'cargo'
    dataset_name = 'cargo'

    def __init__(self, root='datasets', verbose=True, **kwargs):
        super().__init__()
        
        self.root = osp.abspath(osp.expanduser(root))
        self.dataset_dir = self.root
        
        self.train_dir = osp.join(self.dataset_dir, 'train')
        self.query_dir = osp.join(self.dataset_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'gallery')

        self._check_directories()
        
        self.train = self.process_dir(self.train_dir, is_train=True)
        self.query = self.process_dir(self.query_dir, is_train=False)
        self.gallery = self.process_dir(self.gallery_dir, is_train=False)

        (self.num_train_pids, self.num_train_imgs, 
         self.num_train_cams, self.num_train_vids) = self.get_imagedata_info(self.train)
        (self.num_query_pids, self.num_query_imgs,
         self.num_query_cams, self.num_query_vids) = self.get_imagedata_info(self.query)
        (self.num_gallery_pids, self.num_gallery_imgs,
         self.num_gallery_cams, self.num_gallery_vids) = self.get_imagedata_info(self.gallery)

        if verbose:
            self.print_dataset_statistics(self.train, self.query, self.gallery)

    def _check_directories(self):
        
        required_dirs = {
            'Dataset root': self.dataset_dir,
            'Train': self.train_dir,
            'Query': self.query_dir,
            'Gallery': self.gallery_dir
        }
        
        missing = []
        for name, path in required_dirs.items():
            if not osp.exists(path):
                missing.append(f"{name}: {path}")
        
        if missing:
            raise FileNotFoundError(
                "Missing required directories:\n" + "\n".join(missing)
            )

    def process_dir(self, dir_path, is_train):
        
        img_paths = []
        for cam_index in range(13):
            img_paths = img_paths + glob.glob(osp.join(dir_path, f'Cam{cam_index + 1}', '*.jpg'))

        data = []
        pid_container = set()
        
        for img_path in img_paths:
            
            img_name = os.path.basename(img_path)
            pid = int(img_name.split('_')[2])
            pid_container.add(pid)
        
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        
        for img_path in img_paths:
            
            img_name = os.path.basename(img_path)
            pid = int(img_name.split('_')[2])
            camid = int(img_name.split('_')[0][3:])
            viewid = 0 if camid <= 5 else 1  
            camid -= 1  
            
            if is_train:
                pid = pid2label[pid]

            data.append((
                img_path,
                pid,    
                camid,  
                viewid  
            ))
        
        return data

    def __repr__(self):
        return f'{self.__class__.__name__}()'

class CargoAA(Cargo):
    
    dataset_name = 'cargo_aa'

    def process_dir(self, dir_path, is_train):
        
        img_paths = []
        for cam_index in range(13):
            img_paths = img_paths + glob.glob(osp.join(dir_path, f'Cam{cam_index + 1}', '*.jpg'))

        data = []
        pid_container = set()
        
        for img_path in img_paths:
            
            img_name = os.path.basename(img_path)
            pid = int(img_name.split('_')[2])
            camid = int(img_name.split('_')[0][3:])
            viewid = 0 if camid <= 5 else 1  
            
            if viewid == 1:  
                continue
                
            pid_container.add(pid)
        
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        
        for img_path in img_paths:
            
            img_name = os.path.basename(img_path)
            pid = int(img_name.split('_')[2])
            camid = int(img_name.split('_')[0][3:])
            viewid = 0 if camid <= 5 else 1  
            camid -= 1  
            
            if viewid == 1:  
                continue
            
            
            if is_train:
                pid = pid2label[pid]

            data.append((
                img_path,
                pid,
                camid,
                viewid
            ))
        
        return data

class CargoGG(Cargo):
    
    dataset_name = 'cargo_gg'
    
    def process_dir(self, dir_path, is_train):
        
        img_paths = []
        for cam_index in range(13):
            img_paths = img_paths + glob.glob(osp.join(dir_path, f'Cam{cam_index + 1}', '*.jpg'))

        data = []
        pid_container = set()
        
        
        for img_path in img_paths:
            
            img_name = os.path.basename(img_path)
            pid = int(img_name.split('_')[2])
            camid = int(img_name.split('_')[0][3:])
            viewid = 0 if camid <= 5 else 1  
            
            if viewid == 0:  
                continue
                
            pid_container.add(pid)
        
        
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        
        
        for img_path in img_paths:
            
            img_name = os.path.basename(img_path)
            pid = int(img_name.split('_')[2])
            camid = int(img_name.split('_')[0][3:])
            viewid = 0 if camid <= 5 else 1  
            
            if viewid == 0:  
                continue
                
            camid -= 1  
            
            
            if is_train:
                pid = pid2label[pid]

            data.append((
                img_path,
                pid,
                camid,
                viewid
            ))
        
        return data

class CargoAG(Cargo):
    
    dataset_name = 'cargo_ag'
    
    def process_dir(self, dir_path, is_train):
        
        img_paths = []
        for cam_index in range(13):
            img_paths = img_paths + glob.glob(osp.join(dir_path, f'Cam{cam_index + 1}', '*.jpg'))

        data = []
        pid_container = set()
        
        
        for img_path in img_paths:
            
            img_name = os.path.basename(img_path)
            pid = int(img_name.split('_')[2])
            pid_container.add(pid)
        
        
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        
        
        for img_path in img_paths:
            
            img_name = os.path.basename(img_path)
            pid = int(img_name.split('_')[2])
            camid = int(img_name.split('_')[0][3:])
            viewid = 0 if camid <= 5 else 1  
            
            
            camid = 1 if camid <= 5 else 2
            camid -= 1  
            
            
            if is_train:
                pid = pid2label[pid]

            data.append((
                img_path,
                pid,
                camid,
                viewid
            ))
        
        return data

if __name__ == "__main__":
    def test_cargo():
        dataset = Cargo(root='datasets')
        aa_dataset = CargoAA(root='datasets')
        gg_dataset = CargoGG(root='datasets')
        ag_dataset = CargoAG(root='datasets')
    test_cargo()
