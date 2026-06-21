
import os
import glob
import random

import yaml 

import torch
from torch.utils import data

import numpy as np

from PIL import Image

import h5py

category_ids = {
    '02691156': 0,
    '02747177': 1,
    '02773838': 2,
    '02801938': 3,
    '02808440': 4,
    '02818832': 5,
    '02828884': 6,
    '02843684': 7,
    '02871439': 8,
    '02876657': 9, 
    '02880940': 10,
    '02924116': 11,
    '02933112': 12,
    '02942699': 13,
    '02946921': 14,
    '02954340': 15,
    '02958343': 16,
    '02992529': 17,
    '03001627': 18,
    '03046257': 19,
    '03085013': 20,
    '03207941': 21,
    '03211117': 22,
    '03261776': 23,
    '03325088': 24,
    '03337140': 25,
    '03467517': 26,
    '03513137': 27,
    '03593526': 28,
    '03624134': 29,
    '03636649': 30,
    '03642806': 31,
    '03691459': 32,
    '03710193': 33,
    '03759954': 34,
    '03761084': 35,
    '03790512': 36,
    '03797390': 37,
    '03928116': 38,
    '03938244': 39,
    '03948459': 40,
    '03991062': 41,
    '04004475': 42,
    '04074963': 43,
    '04090263': 44,
    '04099429': 45,
    '04225987': 46,
    '04256520': 47,
    '04330267': 48,
    '04379243': 49,
    '04401088': 50,
    '04460130': 51,
    '04468005': 52,
    '04530566': 53,
    '04554684': 54,
}

class ShapeNet(data.Dataset):
    def __init__(self, dataset_folder, split, categories=['03001627'], transform=None, sampling=True, num_samples=4096, return_surface=True, surface_sampling=True, pc_size=2048, replica=16):
        
        self.pc_size = pc_size

        self.transform = transform
        self.num_samples = num_samples
        self.sampling = sampling
        self.split = split

        self.dataset_folder = dataset_folder
        self.return_surface = return_surface
        self.surface_sampling = surface_sampling

        self.dataset_folder = dataset_folder
        self.point_folder = os.path.join(self.dataset_folder, 'ShapeNetV2_point')
        self.mesh_folder = os.path.join(self.dataset_folder, 'ShapeNetV2_watertight')

        if categories is None:
            categories = os.listdir(self.point_folder)
            categories = [c for c in categories if os.path.isdir(os.path.join(self.point_folder, c)) and c.startswith('0')]
        categories.sort()

        print(categories)

        self.models = []
        for c_idx, c in enumerate(categories):
            subpath = os.path.join(self.point_folder, c)
            assert os.path.isdir(subpath)

            split_file = os.path.join(subpath, split + '.lst')
            with open(split_file, 'r') as f:
                models_c = f.read().split('\n')
            
            self.models += [
                {'category': c, 'model': m.replace('.npz', '')}
                for m in models_c
            ]

        self.replica = replica

    def __getitem__(self, idx):
        idx = idx % len(self.models)

        category = self.models[idx]['category']
        model = self.models[idx]['model']
        
        point_path = os.path.join(self.point_folder, category, model+'.npz')
        try:
            with np.load(point_path) as data:
                vol_points = data['vol_points']
                vol_label = data['vol_label']
                near_points = data['near_points']
                near_label = data['near_label']
        except Exception as e:
            print(e)
            print(point_path)

        with open(point_path.replace('.npz', '.npy'), 'rb') as f:
            scale = np.load(f).item()

        if self.return_surface:
            pc_path = os.path.join(self.mesh_folder, category, '4_pointcloud', model+'.npz')
            with np.load(pc_path) as data:
                surface = data['points'].astype(np.float32)
                surface = surface * scale
            if self.surface_sampling:
                ind = np.random.default_rng().choice(surface.shape[0], self.pc_size, replace=False)
                surface = surface[ind]
            surface = torch.from_numpy(surface)

        if self.sampling:
            ind = np.random.default_rng().choice(vol_points.shape[0], self.num_samples, replace=False)
            vol_points = vol_points[ind]
            vol_label = vol_label[ind]

            ind = np.random.default_rng().choice(near_points.shape[0], self.num_samples, replace=False)
            near_points = near_points[ind]
            near_label = near_label[ind]

        
        vol_points = torch.from_numpy(vol_points)
        vol_label = torch.from_numpy(vol_label).float()

        if self.split == 'train':
            near_points = torch.from_numpy(near_points)
            near_label = torch.from_numpy(near_label).float()

            points = torch.cat([vol_points, near_points], dim=0)
            labels = torch.cat([vol_label, near_label], dim=0)
        else:
            points = vol_points
            labels = vol_label

        if self.transform:
            surface, points = self.transform(surface, points)

        if self.return_surface:
            return points, labels, surface, category_ids[category]
        else:
            return points, labels, category_ids[category]

    def __len__(self):
        if self.split != 'train':
            return len(self.models)
        else:
            return len(self.models) * self.replica




class PointFusionDataset(data.Dataset):
    def __init__(self, args, rootpath, mode='train', use_init=True):
        self.args = args
        self.root = rootpath
        self.mode = mode
        self.use_init = use_init

        self.subjects = self.get_subjects()

        self.SMPL = os.path.join(self.root,"../","../",'smplx')
        self.OBJ = os.path.join(self.root,'../../','mesh')


    

    def get_subjects(self):
        if self.mode == 'debug':
            return ['0428']
        
        if self.mode =='train':
            train_subs_path = 'train.txt'
            train_subjects = np.loadtxt(train_subs_path, dtype=str)
            return sorted(list(set(train_subjects)))
            #return ['0000','0000','0000','0000']#,'0004','0005','0006','0007']
        
        elif self.mode == 'val':
            val_subs_path = 'test.txt'
            val_subjects = np.loadtxt(val_subs_path, dtype=str)
            return sorted(list(set(val_subjects)))
            #return ['0000','0001','0002']
        
        elif self.mode == 'inference' :
            test_subs_path = 'test.txt'
            test_subjects = np.loadtxt(test_subs_path, dtype=str)
            return sorted(list(set(test_subjects)))
            #return ['0000','0001','0002']
        
        else :
            raise NotImplementedError
        

    def get_box_fromfile(self,subject):
        srf_sample = '/home/leinyun/winshare_1/dataset/thuman2_srf_sample'
        qry_sample = '/home/leinyun/winshare_1/dataset/thuman2_qry_sample'
        smplx_srf_sample = '/home/leinyun/winshare_1/dataset/thuman2_smplx_srf_sample'
        srf_sample_path = os.path.join(srf_sample,subject+'.npz')
        qry_sample_path = os.path.join(qry_sample,subject+'.npz')
        smplx_srf_sample_path = os.path.join(smplx_srf_sample,subject+'.npz')

        data = np.load(srf_sample_path)
        srf_samples = data['array']
        N = len(srf_samples)
        selected_indices = np.random.choice(N, size=self.args.point_cloud_size, replace=False)
        srf_samples = srf_samples[selected_indices]
        #srf_samples = srf_samples[:self.args.point_cloud_size]

        data = np.load(smplx_srf_sample_path)
        smplx_srf_samples = data['array']
        N = len(smplx_srf_samples)
        selected_indices = np.random.choice(N, size=4096, replace=False)
        smplx_srf_samples = smplx_srf_samples[selected_indices]

        data = np.load(qry_sample_path)
        qry_samples = data['array']
        N = len(qry_samples)
        selected_indices = np.random.choice(N, size=self.args.qry_pts_size, replace=False)
        qry_samples = qry_samples[selected_indices]
        qry_pts = qry_samples[:,:3]
        labels = qry_samples[:,3] 
        labels[labels > 0] = 1
        labels[labels <= 0] = 0
        #labels = labels * 10


        return{
            'pc': torch.from_numpy(srf_samples).float(),
            'qry_pts': torch.from_numpy(qry_pts).float(),
            'labels': torch.from_numpy(labels).float(),
            'smplx_pc': torch.from_numpy(smplx_srf_samples).float(),
        }




    
    def __len__(self):
        return len(self.subjects) 
    


    def __getitem__(self,index):
        tmp = index 
        sid = tmp % len(self.subjects)

        subject = self.subjects[sid]

        res = {
            'name': subject,
        }

        box_data = self.get_box_fromfile(subject)
        res.update(box_data)

        return res['qry_pts'],res['labels'],res['pc'],res['smplx_pc']
            
