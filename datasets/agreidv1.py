import glob
import re
import mat4py
import pandas as pd
import torch
import os.path as osp
from .bases import BaseImageDataset

class AG_ReID(BaseImageDataset):
    
    dataset_dir = 'AG-ReID'

    def __init__(self, root='./data', verbose=True, **kwargs):
        super(AG_ReID, self).__init__()
        self.dataset_dir = osp.abspath(osp.expanduser(root))
        self.train_dir = osp.join(self.dataset_dir, 'bounding_box_train')

        self.query_c0_dir = osp.join(self.dataset_dir, 'query_all_c0')
        self.query_c3_dir = osp.join(self.dataset_dir, 'query_all_c3')
        self.gallery_c0_dir = osp.join(self.dataset_dir, 'bounding_box_test_all_c0')
        self.gallery_c3_dir = osp.join(self.dataset_dir, 'bounding_box_test_all_c3')

        self.qut_attribute_path = osp.join(self.dataset_dir, 'qut_attribute_v4_88_attributes.mat')
        self.attribute_dict_all = self.generate_attribute_dict(self.qut_attribute_path, "qut_attribute")

        self._check_before_run()

        train = self._process_dir(self.train_dir, is_train=True)
        
        self.query_c0 = self._process_dir(self.query_c0_dir, is_train=False)
        self.query_c3 = self._process_dir(self.query_c3_dir, is_train=False)
        self.gallery_c0 = self._process_dir(self.gallery_c0_dir, is_train=False)
        self.gallery_c3 = self._process_dir(self.gallery_c3_dir, is_train=False)
        
        query = self.query_c0 + self.query_c3
        gallery = self.gallery_c0 + self.gallery_c3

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
        if not osp.exists(self.query_c0_dir):
            raise RuntimeError("'{}' is not available".format(self.query_c0_dir))
        if not osp.exists(self.query_c3_dir):
            raise RuntimeError("'{}' is not available".format(self.query_c3_dir))
        if not osp.exists(self.gallery_c0_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_c0_dir))
        if not osp.exists(self.gallery_c3_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_c3_dir))
        if not osp.exists(self.qut_attribute_path):
            raise RuntimeError("'{}' is not available".format(self.qut_attribute_path))

    def _process_dir(self, dir_path, is_train=True):
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        
        pattern_pid = re.compile(r'P([-\d]+)T([-\d]+)A([-\d]+)')
        pattern_camid = re.compile(r'C(\d+)F(\d+)')

        
        pid_container = set()
        for img_path in img_paths:
            fname = osp.split(img_path)[-1]
            pid_parts = pattern_pid.search(fname)
            if pid_parts:
                pid_part1, pid_part2, pid_part3 = pid_parts.groups()
                pid = int(pid_part1 + pid_part2 + pid_part3)
                pid_container.add(pid)
            
        
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        data = []
        for img_path in img_paths:
            fname = osp.split(img_path)[-1]
            
            
            pid_parts = pattern_pid.search(fname)
            if not pid_parts:
                print(f"Warning: Cannot parse ID from filename: {fname}")
                continue
                
            pid_part1, pid_part2, pid_part3 = pid_parts.groups()
            pid = int(pid_part1 + pid_part2 + pid_part3)
                
            camid_match = pattern_camid.search(fname)
            if not camid_match:
                print(f"Warning: Cannot parse camera ID from filename: {fname}")
                continue
                
            camid = int(camid_match.group(1))
            
            
            camid_map = {0: 0, 3: 1}
            camid = camid_map.get(camid, 0)  
            
            
            viewid = 0 if camid == 0 else 1

            p_attribute = self.attribute_dict_all[str(pid)]
            p_attribute = p_attribute.float()

            
            if is_train:
                pid = pid2label[pid]
                
            
            data.append((img_path, pid, camid, viewid))

        return data

    def generate_attribute_dict(self, dir_path: str, dataset: str):
        
        mat_attribute_train = mat4py.loadmat(dir_path)[dataset]["train"]
        mat_attribute_train = pd.DataFrame(mat_attribute_train, index=mat_attribute_train['image_index']).astype(int)

        mat_attribute_test = mat4py.loadmat(dir_path)[dataset]["test"]
        mat_attribute_test = pd.DataFrame(mat_attribute_test, index=mat_attribute_test['image_index']).astype(int)

        mat_attribute = mat_attribute_train.add(mat_attribute_test, fill_value=0)
        mat_attribute = mat_attribute.drop(['image_index'], axis=1)

        self.key_attribute = list(mat_attribute.keys())

        h, w = mat_attribute.shape
        dict_attribute = dict()

        for i in range(h):
            row = mat_attribute.iloc[i:i + 1, :].values.reshape(-1)
            dict_attribute[str(int(mat_attribute.index[i]))] = torch.tensor(row[0:].astype(int)) * 2 - 3

        return dict_attribute

    def name_of_attribute(self):
        
        if self.key_attribute:
            print(self.key_attribute)
            return self.key_attribute
        else:
            assert False
            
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

class AG_ReID_A2G(AG_ReID):
    
    dataset_name = 'agreidv1_a2g'
    
    def __init__(self, root='./data', verbose=True, **kwargs):
        
        super(AG_ReID_A2G, self).__init__(root, verbose=False, **kwargs)
        
        
        self.query = self.query_c0  
        self.gallery = self.gallery_c3  
        
        
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)
        
        if verbose:
            self.print_dataset_statistics(self.train, self.query, self.gallery)

class AG_ReID_G2A(AG_ReID):
    
    dataset_name = 'agreidv1_g2a'
    
    def __init__(self, root='./data', verbose=True, **kwargs):
        
        super(AG_ReID_G2A, self).__init__(root, verbose=False, **kwargs)
        self.query = self.query_c3  
        self.gallery = self.gallery_c0  
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)
        
        if verbose:
            self.print_dataset_statistics(self.train, self.query, self.gallery)
