import open3d.ml.torch as ml3d  # or open3d.ml.tf as ml3d
import open3d.ml as _ml3d
from open3d.ml.vis import Visualizer, BoundingBox3D, LabelLUT
import os

# exmaples on https://github.com/isl-org/Open3D-ML/blob/main/docs/howtos.md

cfg_file = "/workspace/repos/src/pointrcnn_kitti.yml"    # pointrcnn_kitti, pointpillars_kitti
cfg = _ml3d.utils.Config.load_from_file(cfg_file)
cfg.dataset['dataset_path'] = "/workspace/data/kitti_dataset"

# construct a dataset by specifying dataset_path
dataset = ml3d.datasets.KITTI(cfg.dataset.pop('dataset_path', None), **cfg.dataset)

# create the model with random initialization.
# Load the PointPillars model or PointRCNN
model = ml3d.models.PointRCNN(device='cuda', **cfg.model)    # ml3d.models.PointPillars(devic='cuda', **cfg.model)

# Create the ML pipeline
pipeline = ml3d.pipelines.ObjectDetection(model, dataset=dataset, split='train', device='cuda', **cfg.pipeline)

# download the weights.
ckpt_folder = "./logs/"
os.makedirs(ckpt_folder, exist_ok=True)
#ckpt_path = ckpt_folder + "pointpillars_kitti_202012221652utc.pth"
ckpt_path = ckpt_folder + "pointrcnn_kitti_202105071146utc.pth"
pointpillar_url = "https://storage.googleapis.com/open3d-releases/model-zoo/pointrcnn_kitti_202105071146utc.pth"
#pointpillar_url = "https://storage.googleapis.com/open3d-releases/model-zoo/pointpillars_kitti_202012221652utc.pth"
if not os.path.exists(ckpt_path):
    cmd = f"wget {pointpillar_url} -O {ckpt_path}"
    os.system(cmd)

# load the parameters of the model
# pipeline.load_ckpt(ckpt_path=ckpt_path)

# prints training progress in the console.
pipeline.run_train()




'''

cls: 0.409 -> class loss so loss of which class was predicted
reg: 0.000 -> bbox difference
loss: 0.409 -> some metric is used, from that the model weight get adjusted

1. don't use pretrained weights! train from scratch without pipeline.load_ckpt fct.
    save your traning weights
2. optional: look up how to get the loss value from training and display it, 
    e.g. in a plot with x axis iteration and y loss or via tensorboard
3. use this trained weights and test it and visulize results
    see visualization script: /workspace/data/info4/0001_20240410_113933/inferencing/open3ml_test.py
    adjust pipeline.load_ckpt(....) to your path


important parameters at config
  classes: ['Car']
    possible are
        All kitti classes:
        0:'Pedestrian'
        1:'Cyclist'
        2:'Car'
        3:'Van'
        4:'Person_sitting'
        5:'DontCare'

  optimizer:
    lr: 0.002 # adjust that as you need

    batch_size: 1 # leave it to one larger could cause gpu memory problems
    max_epoch: 10   # change it on how long your training should be. 10 means from the split all frames will be seen exactly ten times
'''

### Vizualization of the results
test_split = dataset.get_split("test")

vis = Visualizer()  # Erzeugt ein Visualizer-Objekt für die Visualisierung der Punktwolken und Bounding Boxes
lut = LabelLUT()    # Erzeugt ein Label Look-Up Table (LUT), um die Labels zu verwalten
for val in sorted(dataset.label_to_names.keys()):   # Iteriert über alle Labels im Dataset und fügt sie dem LUT hinzu
    lut.add_label(val, val)

pcds = []   # Initialisiert eine leere Liste für die zu visualisierenden Punktwolken-Daten
bboxs = []  # Initialisiert eine leere Liste für die Bounding-Box-Daten

for idx in range(0, 25, 1): # Iteriert über die ersten 25 Datensätze im Testsplit

    # run inference on a single example.
    # returns dict with 'predict_labels' and 'predict_scores'
    data = test_split.get_data(idx) # Ruft die Daten für den aktuellen Index aus dem Testsplit ab
    data['point'] = data['point'][:, :3] # Nur für PointRCNN wichtig (!), da dieser nur die xyz-Koordinaten benötigt
    true_val = data['bounding_boxes']   # Holt die Ground-Truth-Bounding-Box-Daten aus den Daten
    result = pipeline.run_inference(data)   # Führt die Inferenz auf den Daten durch und erhält das Ergebnis der Objekterkennung
    
    pred = {    # Erstellt ein Vorhersage-Objekt mit einem Namen und den Punktwolken-Daten
        "name": 'KITTI_pred' + '_' + str(idx),
        'points': data['point']
    }
    
    pcds.append(pred)   # Fügt das Vorhersage-Objekt zur Liste der Punktwolken-Daten hinzu
    bboxs.append(result[0]) #  Fügt das erste Ergebnis der Bounding Box zur Liste der Bounding-Box-Daten hinzu

vis.visualize([pcds[0]], lut, bounding_boxes=bboxs[0])  # Visualisiert die erste Punktwolke und die zugehörigen Bounding-Boxes



# model = ml3d.models.PointPillars(**cfg.model)

# pipeline = ml3d.pipelines.ObjectDetection(model, dataset=dataset, device="gpu", **cfg.pipeline)

# # create the model with random initialization.
# model = PointPillars()

# model = ml3d.models.PointPillars(**cfg.model)

# pipeline = ml3d.pipelines.ObjectDetection(model, dataset=dataset, device="gpu", **cfg.pipeline)

# # create the model with random initialization.
# model = PointPillars()

# optional

# # get the 'all' split that combines training, validation and test set
# all_split = dataset.get_split('all')``

# # print the attributes of the first datum
# print(all_split.get_attr(0))

# # print the shape of the first point cloud
# print(all_split.get_data(0)['point'].shape)




