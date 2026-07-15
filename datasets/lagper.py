import glob
import re
import os.path as osp
import warnings

from .bases import BaseImageDataset

class LAGPeR(BaseImageDataset):
    
    dataset_dir = 'LAGPeR'
    dataset_name = "lagper"

    def __init__(self, root='./data', verbose=True, **kwargs):
        super(LAGPeR, self).__init__()
        self.dataset_dir = osp.abspath(osp.expanduser(root))
        self.train_dir = osp.join(self.dataset_dir, 'bounding_box_train')
        self.setting_text = osp.join(self.dataset_dir, 'exp5_G2A+G.txt')

        self._check_before_run()

        train = self._process_dir(self.train_dir, is_train=True)
        query, gallery = self.process_setting_txt(self.dataset_dir, self.setting_text)

        if verbose:
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    def _check_before_run(self):
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.setting_text):
            raise RuntimeError("'{}' is not available".format(self.setting_text))
    
    def _process_dir(self, dir_path, is_train=True):
        img_paths = glob.glob(osp.join(dir_path, '**/*.jpg'))
        pattern = re.compile(r'([-\d]+)_c([-\d]+)')

        pid_container = set()
        for img_path in img_paths:
            fname = osp.split(img_path)[-1]
            pid, _ = map(int, pattern.search(fname).groups())
            pid_container.add(pid)
            
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        data = []
        for img_path in img_paths:
            fname = osp.split(img_path)[-1]
            pid, original_camid = map(int, pattern.search(img_path).groups())
            
            if original_camid in [3, 6, 9, 13, 16, 19, 22]: 
                viewid = 0  
            else:
                viewid = 1  
                
            camid = original_camid
            if camid > 10:
                camid -= 1
                
            if pid == -1:
                continue
            
            if is_train:
                pid = pid2label[pid]
                
            data.append((img_path, pid, camid, viewid))
            
        return data

    def process_setting_txt(self, path, text_path):
        pattern = re.compile(r'([-\d]+)_c([-\d]+)')
        query = []
        gallery = []      
        with open(text_path, 'r') as f:
            for line in f:
                img_path = line.strip()  
                full_path = osp.join(path, img_path)
                
                if not osp.exists(full_path):
                    warnings.warn(f"File does not exist: {full_path}")
                    continue
                    
                match = pattern.search(full_path)
                if not match:
                    warnings.warn(f"Cannot parse filename: {full_path}")
                    continue
                    
                pid, original_camid = map(int, match.groups())
                
                if original_camid in [3, 6, 9, 13, 16, 19, 22]: 
                    viewid = 0  
                else:
                    viewid = 1  
                    
                camid = original_camid
                if camid > 10:
                    camid -= 1
                
                split_p = img_path.split('/')[0]
                split = split_p.split('_')[0]
                
                if split == 'query':
                    query.append((full_path, pid, camid, viewid))
                else:
                    gallery.append((full_path, pid, camid, viewid))
        return query, gallery
        
    def get_imagedata_info(self, data):
        pids, cams, views = [], [], []
        for _, pid, camid, viewid in data:
            pids.append(pid)
            cams.append(camid)
            views.append(viewid)
        pids = set(pids)
        cams = set(cams)
        views = set(views)
        num_pids = len(pids)
        num_cams = len(cams)
        num_views = len(views)
        num_imgs = len(data)
        return num_pids, num_imgs, num_cams, num_views

class LAGPeR_A2G(LAGPeR):
    dataset_name = "lagper_a2g"
    
    def __init__(self, root='./data', verbose=True, **kwargs):
        super(LAGPeR_A2G, self).__init__(root, verbose=False, **kwargs)
        self.setting_text = osp.join(self.dataset_dir, 'exp3_A2G+.txt')
        
        query, gallery = self.process_setting_txt(self.dataset_dir, self.setting_text)
        
        self.query = query
        self.gallery = gallery
        
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)
        
        if verbose:
            self.print_dataset_statistics(self.train, self.query, self.gallery)

class LAGPeR_G2A(LAGPeR):
    dataset_name = "lagper_g2a"
    
    def __init__(self, root='./data', verbose=True, **kwargs):
        super(LAGPeR_G2A, self).__init__(root, verbose=False, **kwargs)
        self.setting_text = osp.join(self.dataset_dir, 'exp4_G2A+.txt')
        
        query, gallery = self.process_setting_txt(self.dataset_dir, self.setting_text)
        
        self.query = query
        self.gallery = gallery
        
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)
        
        if verbose:
            self.print_dataset_statistics(self.train, self.query, self.gallery)

class LAGPeR_G2AG(LAGPeR):
    dataset_name = "lagper_g2ag"
    
    def __init__(self, root='./data', verbose=True, **kwargs):
        super(LAGPeR_G2AG, self).__init__(root, verbose=False, **kwargs)
        self.setting_text = osp.join(self.dataset_dir, 'exp5_G2A+G.txt')
        
        query, gallery = self.process_setting_txt(self.dataset_dir, self.setting_text)
        
        self.query = query
        self.gallery = gallery
        
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)
        
        if verbose:
            self.print_dataset_statistics(self.train, self.query, self.gallery)
