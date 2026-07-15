import glob
import re
import torch
import os
import os.path as osp

from .bases import BaseImageDataset, read_image

class AG_ReID_v2(BaseImageDataset):
    
    dataset_dir = 'AG-ReID.v2'
    dataset_name = 'agreidv2'

    def __init__(self, root='./data',
                 verbose=True, **kwargs):
        super(AG_ReID_v2, self).__init__()
        self.dataset_dir = osp.abspath(osp.expanduser(root))
        self.train_dir = osp.join(self.dataset_dir, 'train_all')
        self.query_dir = osp.join(self.dataset_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'gallery')
        self.setting_text = osp.join(self.dataset_dir, 'exp1_aerial_to_cctv.txt')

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
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))
        if not osp.exists(self.setting_text):
            raise RuntimeError("'{}' is not available".format(self.setting_text))

    def _process_dir(self, dir_path, is_train=True):
        
        img_paths = glob.glob(osp.join(dir_path, '**/*.jpg'), recursive=True)
        pattern_pid = re.compile(r'P([-\d]+)T([-\d]+)A([-\d]+)')
        pattern_camid = re.compile(r'C([-\d]+)F([-\d]+)')

        
        pid_container = set()
        for img_path in img_paths:
            fname = osp.split(img_path)[-1]
            pid_match = pattern_pid.search(fname)
            if pid_match:
                pid_part1, pid_part2, pid_part3 = pid_match.groups()
                pid = int(pid_part1 + pid_part2 + pid_part3)
                pid_container.add(pid)
            
        
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        data = []

        for img_path in img_paths:
            fname = osp.split(img_path)[-1]

            
            pid_match = pattern_pid.search(fname)
            if not pid_match:
                print(f"Warning: Cannot parse ID from filename: {fname}")
                continue
                
            pid_part1, pid_part2, pid_part3 = pid_match.groups()
            pid = int(pid_part1 + pid_part2 + pid_part3)
                
            
            camid_match = pattern_camid.search(fname)
            if not camid_match:
                print(f"Warning: Cannot parse camera ID from filename: {fname}")
                continue
                
            original_camid = int(camid_match.group(1))

            
            if original_camid == 0:
                mapped_camid = 0  
                viewid = 0  
            else:
                mapped_camid = 1  
                viewid = 1  
            
            
            if is_train:
                pid = pid2label[pid]
                
            
            data.append((img_path, pid, mapped_camid, viewid))
        return data

    def process_setting_txt(self, path, text_path):
        
        pattern_pid = re.compile(r'P([-\d]+)T([-\d]+)A([-\d]+)')
        pattern_camid = re.compile(r'C([-\d]+)F([-\d]+)')
        
        query = []
        gallery = []
        
        with open(text_path, 'r') as f:
            for img_path in f:
                split = img_path.split('/')[0]
                img_path = osp.join(path, img_path[:-1])  
                
                pid_part1, pid_part2, pid_part3 = pattern_pid.search(img_path).groups()
                pid = int(pid_part1 + pid_part2 + pid_part3)

                camid, frameid = pattern_camid.search(img_path).groups()
                camid = int(camid)
                
                
                if camid == 0:
                    mapped_camid = 0  
                    viewid = 0  
                else:
                    mapped_camid = 1  
                    viewid = 1  
                
                if split == 'query':
                    query.append((img_path, pid, mapped_camid, viewid))
                else:
                    gallery.append((img_path, pid, mapped_camid, viewid))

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

class AG_ReID_v2_C2A(AG_ReID_v2):
    
    dataset_name = 'agreidv2_c2a'
    
    def __init__(self, root='./data', verbose=True, **kwargs):
        
        super(AG_ReID_v2_C2A, self).__init__(root, verbose=False, **kwargs)
        self.setting_text = osp.join(self.dataset_dir, 'exp4_cctv_to_aerial.txt')
        
        
        query, gallery = self.process_setting_txt(self.dataset_dir, self.setting_text)
        
        
        self.query = query
        self.gallery = gallery
        
        
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)
        
        if verbose:
            self.print_dataset_statistics(self.train, self.query, self.gallery)

class AG_ReID_v2_A2C(AG_ReID_v2):
    
    dataset_name = 'agreidv2_a2c'
    
    def __init__(self, root='./data', verbose=True, **kwargs):
        
        super(AG_ReID_v2_A2C, self).__init__(root, verbose=False, **kwargs)
        self.setting_text = osp.join(self.dataset_dir, 'exp1_aerial_to_cctv.txt')
        
        
        query, gallery = self.process_setting_txt(self.dataset_dir, self.setting_text)
        
        
        self.query = query
        self.gallery = gallery
        
        
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)
        
        if verbose:
            self.print_dataset_statistics(self.train, self.query, self.gallery)

class AG_ReID_v2_A2W(AG_ReID_v2):
    
    dataset_name = 'agreidv2_a2w'
    
    def __init__(self, root='./data', verbose=True, **kwargs):
        
        super(AG_ReID_v2_A2W, self).__init__(root, verbose=False, **kwargs)
        self.setting_text = osp.join(self.dataset_dir, 'exp2_aerial_to_wearable.txt')
        
        
        query, gallery = self.process_setting_txt(self.dataset_dir, self.setting_text)
        
        
        self.query = query
        self.gallery = gallery
        
        
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)
        
        if verbose:
            self.print_dataset_statistics(self.train, self.query, self.gallery)

class AG_ReID_v2_W2A(AG_ReID_v2):
    
    dataset_name = 'agreidv2_w2a'
    
    def __init__(self, root='./data', verbose=True, **kwargs):
        
        super(AG_ReID_v2_W2A, self).__init__(root, verbose=False, **kwargs)
        self.setting_text = osp.join(self.dataset_dir, 'exp5_wearable_to_aerial.txt')
        
        
        query, gallery = self.process_setting_txt(self.dataset_dir, self.setting_text)
        
        
        self.query = query
        self.gallery = gallery
        
        
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)
        
        if verbose:
            self.print_dataset_statistics(self.train, self.query, self.gallery)

if __name__ == "__main__":
    def test_ag_reid_v2_protocols():
        dataset = AG_ReID_v2(root='./data')
        a2c_dataset = AG_ReID_v2_A2C(root='./data')
        c2a_dataset = AG_ReID_v2_C2A(root='./data')
        a2w_dataset = AG_ReID_v2_A2W(root='./data')
        w2a_dataset = AG_ReID_v2_W2A(root='./data')
    test_ag_reid_v2_protocols()
