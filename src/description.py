import os
import json
import numpy as np
import glob
from pathlib import Path
from open3d.ml.torch.datasets import Custom3D
import open3d.ml as _ml3d
from open3d._ml3d.datasets.base_dataset import BaseDataset

class DatumaroDataset(BaseDataset):
    def __init__(self,
                 dataset_path,
                 name='CustomDataset',
                 cache_dir='./logs/cache',
                 use_cache=False,
                 num_points=65536,
                 class_weights=[],
                 test_result_folder='./test',
                 val_files=['Custom.ply'],
                 **kwargs):
        super().__init__(dataset_path=dataset_path,
                         name=name,
                         cache_dir=cache_dir,
                         use_cache=use_cache,
                         num_points=num_points,
                         ignored_label_inds=ignored_label_inds,
                         test_result_folder=test_result_folder,
                         **kwargs)

        cfg = self.cfg

        self.dataset_path = cfg.dataset_path
        self.label_to_names = self.get_label_to_names()

        self.num_classes = len(self.label_to_names)
        self.label_values = np.sort([k for k, v in self.label_to_names.items()])
        self.label_to_idx = {l: i for i, l in enumerate(self.label_values)}
        self.ignored_labels = np.array(cfg.ignored_label_inds)

        self.train_dir = str(Path(cfg.dataset_path) / cfg.train_dir)
        self.val_dir = str(Path(cfg.dataset_path) / cfg.val_dir)
        self.test_dir = str(Path(cfg.dataset_path) / cfg.test_dir)

        self.train_files = [f for f in glob.glob(self.train_dir + "/*.npy")]
        self.val_files = [f for f in glob.glob(self.val_dir + "/*.npy")]
        self.test_files = [f for f in glob.glob(self.test_dir + "/*.npy")]


if __name__ == "__main__":
    cfg_file = "pointpillars_kitti.yml"
    cfg = _ml3d.utils.Config.load_from_file(cfg_file)
    cfg.dataset['dataset_path'] = "/workspace/data/dataset/task_0009"




# class DatumaroDataset:
#     def __init__(self, dataset_path):
#         self.dataset_path = dataset_path
#         self.annotations_path = os.path.join(dataset_path, 'annotations', 'default.json')
#         self.point_clouds_path = os.path.join(dataset_path, 'point_clouds', 'default')
#         self.annotations = self.load_annotations()

#     def load_annotations(self):
#         with open(self.annotations_path, 'r') as f:
#             annotations = json.load(f)
#         return annotations

#     def get_point_cloud_path(self, item_id):
#         return os.path.join(self.point_clouds_path, f"{item_id}.pcd")

#     def __len__(self):
#         return len(self.annotations['items'])

#     def __getitem__(self, idx):
#         item = self.annotations['items'][idx]
#         item_id = item['id']
#         point_cloud_path = self.get_point_cloud_path(item_id)
#         # Load point cloud and annotation here
#         point_cloud = self.load_point_cloud(point_cloud_path)
#         annotation = item['annotations']
#         return point_cloud, annotation

#     def load_point_cloud(self, path):
#         # Implement point cloud loading logic here
#         pass

# class CustomDatumaroDataset(Custom3D):
#     def __init__(self, dataset_path, name='Custom3D', cache_dir='./logs/cache', use_cache=False,
#                  num_points=65536, ignored_label_inds=[], test_result_folder='./test', **kwargs):

#         self.dataset_path = dataset_path
#         self.datumaro_dataset = DatumaroDataset(dataset_path)
#         self.label_to_names = self.get_label_to_names()
#         self.num_classes = len(self.label_to_names)
#         self.label_values = np.sort([k for k, v in self.label_to_names.items()])
#         self.label_to_idx = {l: i for i, l in enumerate(self.label_values)}
#         self.ignored_labels = np.array(ignored_label_inds)

#         self.train_files = [f for f in glob.glob(os.path.join(dataset_path, "train", "*.pcd"))]
#         self.val_files = [f for f in glob.glob(os.path.join(dataset_path, "val", "*.pcd"))]
#         self.test_files = [f for f in glob.glob(os.path.join(dataset_path, "test", "*.pcd"))]

#     @staticmethod
#     def get_label_to_names():
#         return {
#             0: 'Unclassified',
#             1: 'Ground',
#             2: 'Road_markings',
#             3: 'Natural',
#             4: 'Building',
#             5: 'Utility_line',
#             6: 'Pole',
#             7: 'Car',
#             8: 'Fence'
#         }

#     # def get_split(self, split):
#     #     return Custom3DSplit(self, split=split)

#     def get_split_list(self, split):
#         if split in ['test', 'testing']:
#             return self.test_files
#         elif split in ['val', 'validation']:
#             return self.val_files
#         elif split in ['train', 'training']:
#             return self.train_files
#         elif split in ['all']:
#             return self.train_files + self.val_files + self.test_files
#         else:
#             raise ValueError(f"Invalid split {split}")

#     def is_tested(self, attr):
#         name = attr['name']
#         store_path = os.path.join(self.cfg.test_result_folder, self.name, f"{name}.npy")
#         return os.path.exists(store_path)

#     def save_test_result(self, results, attr):
#         name = attr['name']
#         path = self.cfg.test_result_folder
#         os.makedirs(path, exist_ok=True)

#         pred = results['predict_labels']
#         pred = np.array([self.label_to_names[p] for p in pred])

#         store_path = os.path.join(path, f"{name}.npy")
#         np.save(store_path, pred)




    # # Create the custom dataset
    # dataset = CustomDatumaroDataset(cfg.dataset.pop('dataset_path', None), **cfg.dataset)

    # # Create the model with random initialization
    # model = PointPillars()

    # # Create the pipeline
    # pipeline = ObjectDetection(model=model, dataset=dataset, max_epoch=100)

    # # Train the model
    # pipeline.run_train()




# if __name__ == "__main__":
#     # Define the dataset path
#     dataset_path = "/workspace/data/dataset/task_0009"

#     # Create the custom dataset
#     dataset = Custom3DDataset(dataset_path=dataset_path, use_cache=True)

#     # Create the model with random initialization
#     model = PointPillars()

#     # Create the pipeline
#     pipeline = ObjectDetection(model=model, dataset=dataset, max_epoch=100)

#     # Train the model
#     pipeline.run_train()


    # dataset = CustomDataset(base_dir=dataset_path)
    # all_split = dataset.get_split('all')
    # print(all_split.get_attr(0))


    # dset = CustomDataset(dataset_path)
    # # custom_dataset = load_custom_dataset(dataset_path)

    # # with open(os.path.join(dataset_path, 'annotations', 'default.json'), 'r') as f:
    # #     data = json.load(f)
    # #     # data.keys()
    # #     data['items']   # list of annoation data
    # #     data['items']['annotations']
        

    # print()


   #custom_dataset = load_custom_dataset(dataset_path)
    
