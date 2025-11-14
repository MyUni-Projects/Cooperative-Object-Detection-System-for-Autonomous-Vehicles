import glob
import open3d.ml.torch as ml3d
import open3d as o3d
import os
import json


# loading a custom dataset!
def load_custom_dataset(dataset_path):
 # here only point lcoud, labels missing!
 print("Loading custom dataset")
 pcd_paths = glob.glob(dataset_path+"/*.pcd")
 pcds = []
 for pcd_path in pcd_paths:
  pcds.append(o3d.io.read_point_cloud(pcd_path))
#   pcd = o3d.geometry.PointCloud()

#   pcd.points = o3d.utility.Vector3dVector(o3d.io.read_point_cloud(pcd_path))
#   o3d.visualization.draw_geometries([pcd])
 return pcds

if __name__ == "__main__":
    kitti = "/workspace/data/kitti_dataset"
    dataset_path = "/workspace/data/dataset/task_0009"
    #custom_dataset = load_custom_dataset(cfg.dataset.pop('custom_dataset_path', None))
    
    with open(os.path.join(dataset_path, 'annotations', 'default.json'), 'r') as f:
        data = json.load(f)
        # data.keys()
        data['items']   # list

        



#Defining the Custom Dataset Class!!!!!!

import torch
from torch.utils.data import Dataset, DataLoader
import open3d as o3d
import open3d.ml as ml3d
import numpy as np

class Custom3DDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.data_paths = self._load_data_paths()
        
    def _load_data_paths(self):
        # Implement this method to load your dataset paths
        # For example, you can list all files in the directory
        import os
        data_paths = [os.path.join(self.data_dir, f) for f in os.listdir(self.data_dir) if f.endswith('.pcd')]
        return data_paths
    
    def __len__(self):
        return len(self.data_paths)
    
    def __getitem__(self, idx):
        point_cloud = o3d.io.read_point_cloud(self.data_paths[idx])
        points = np.asarray(point_cloud.points)
        labels = np.zeros(len(points))  # Replace with actual labels if available

        if self.transform:
            points, labels = self.transform(points, labels)
        
        return torch.tensor(points, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)

        
        
        
        
    #Defining Transformations!!!!!
        
        class ToTensor(object):
    def __call__(self, points, labels):
        return torch.tensor(points, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)

class RandomRotate(object):
    def __call__(self, points, labels):
        angle = np.random.uniform(0, 2 * np.pi)
        rotation_matrix = np.array([[np.cos(angle), -np.sin(angle), 0],
                                    [np.sin(angle), np.cos(angle), 0],
                                    [0, 0, 1]])
        points = np.dot(points, rotation_matrix)
        return points, labels

        #The DataLoader!!!!!!!!!
        
        data_dir = '/path/to/your/3d/data'
        transform = ToTensor()  # Add other transformations as needed

        dataset = Custom3DDataset(data_dir, transform=transform)
        dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=4)

        
        #Testing the DataLoader!!!!!!!!!
        
        for epoch in range(num_epochs):
    for i, (points, labels) in enumerate(dataloader):
        # points and labels are now batched tensors
        # points.shape will be [batch_size, num_points, 3]
        # labels.shape will be [batch_size, num_points]

        # Forward pass
        outputs = model(points)
        loss = criterion(outputs, labels)
        
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (i+1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(dataloader)}], Loss: {loss.item():.4f}')

        
        
        
        '''




    
   #custom_dataset = load_custom_dataset(dataset_path)
    
