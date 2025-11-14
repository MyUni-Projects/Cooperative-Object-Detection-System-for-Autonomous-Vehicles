import os  # Importiere das Betriebssystem-Modul für Dateipfade und Dateiverwaltung
import open3d.ml as _ml3d  # Importiere das Open3D-ML Modul für allgemeine Funktionen
import open3d.ml.torch as ml3d  # Importiere das Open3D-ML Modul für PyTorch
from open3d.ml.vis import Visualizer, BoundingBox3D, LabelLUT  # Importiere Visualisierungs- und Label-Tools von Open3D-ML
import json
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# --- Point Pillars Konfiguration und Modell Laden ---
cfg_file = "/workspace/repos/src/inferencing/pointpillars_kitti.yml"  # Pfad zur Konfigurationsdatei für PointPillars
cfg = _ml3d.utils.Config.load_from_file(cfg_file)  # Lade die Konfigurationsdatei

model = ml3d.models.PointPillars(**cfg.model)  # Erstelle das PointPillars-Modell mit den Konfigurationsparametern
cfg.dataset['dataset_path'] = "/workspace/data/kitti_dataset"  # Pfad zum KITTI-Dataset
dataset = ml3d.datasets.KITTI(cfg.dataset.pop('dataset_path', None), **cfg.dataset)  # Erstelle das Dataset-Objekt für KITTI-Daten
pipeline = ml3d.pipelines.ObjectDetection(model, dataset=dataset, device="gpu", **cfg.pipeline)  # Erstelle die Objekterkennungs-Pipeline

# Lade die Modellparameter (falls vortrainierte Daten vorhanden sind!!!)
checkpoint_path = "/workspace/repos/src/inferencing/pointpillars_kitti.pth"  # Pfad zu den gespeicherten Modellparametern
if os.path.exists(checkpoint_path):  # Überprüfe, ob die Datei existiert
    pipeline.load_ckpt(ckpt_path=checkpoint_path)  # Lade die Modellparameter

test_split = dataset.get_split("test")  # Erhalte den Test-Split des Datasets (Rohdaten)

# Dataset-Klasse für die KITTI 3D-Daten und gelabelten Daten aus CVAT
class CVATKitti3DDataset(Dataset):  # Definiert eine Dataset-Klasse für die KITTI 3D-Daten
    def __init__(self, split):  # Speicher den übergebenen Datensatz-Split
        self.split = split  # Verwenden des Splits vom KITTI-Datensatz

    def __len__(self):  # Gibt die Anzahl der Elemente im Dataset zurück
        return len(self.split)  # Rückgabe der Anzahl der Elemente im Split

    def __getitem__(self, idx):     # Methode zum Abrufen eines einzelnen Elements aus dem Dataset
        data = self.split.get_data(idx) # Lädt die Daten für den angegebenen Index
        points = data['point'][:, :3]  # Extrahiere nur die XYZ-Koordinaten
        labels = data['bounding_boxes']  # Lade die Bounding-Boxes als Labels

        return torch.tensor(points, dtype=torch.float32), labels  # Gibt die Punkte und Labels zurück

# Erzeuge den Datensatz und DataLoader
dataset = CVATKitti3DDataset(test_split)  # Erzeuge eine Instanz der Dataset-Klasse
# DataLoader ist eine Klasse zum Laden von Daten in Batches
# Dataset = Datensatz von CVATKitti3DDataset
# batch_size = 8 --> Definiert die Größe jedes Batches, das der DataLoader laden soll
# In diesem Fall werden jeweils 8 Datensätze zu einem Batch zusammengefasst
# shuffle = True --> Mischt die Datensätze vor dem Laden in Batches
# Dies ist wichtig für das Training von neuronalen Netzen, da es hilft, dass das Modell ausgewogene Daten erhält
#  und keine Reihenfolgeabhängigkeiten lernt
dataloader = DataLoader(dataset, batch_size=8, shuffle=True)  

# Einfaches PointNet-Modell
class SimplePointNet(nn.Module):    # Klasse, die von nn.Module erbt, also ein neuronales Netzwerk in PyTorch repräsentiert
    def __init__(self):     # Konstruktor der Klasse --> verschiedene Schichten des neuronalen Netzwerks werden definiert
        super(SimplePointNet, self).__init__()  # Ruft Konstruktor von nn.Module auf
        self.fc1 = nn.Linear(3, 64)  # Fully Connected Layer: Eingabe 3, Ausgabe 64
        self.fc2 = nn.Linear(64, 128)  # Fully Connected Layer: Eingabe 64, Ausgabe 128
        self.fc3 = nn.Linear(128, 1024)  # Fully Connected Layer: Eingabe 128, Ausgabe 1024
        self.fc4 = nn.Linear(1024, 512)  # Fully Connected Layer: Eingabe 1024, Ausgabe 512
        self.fc5 = nn.Linear(512, 256)  # Fully Connected Layer: Eingabe 512, Ausgabe 256
        self.fc6 = nn.Linear(256, 10)  # Fully Connected Layer: Eingabe 256, Ausgabe 10 (Klassenanzahl)

    def forward(self, x):   # Diese Methode definiert den Vorwärtsdurchlauf des neuronalen Netzwerks
        # Sie wird automatisch aufgerufen, wenn Daten durch das Netzwerk fließen.
        # Definiere den Vorwärtsdurchlauf des Netzwerks
        x = F.relu(self.fc1(x))  # Anwendung von ReLU auf fc1
        x = F.relu(self.fc2(x))  # Anwendung von ReLU auf fc2
        x = F.relu(self.fc3(x))  # Anwendung von ReLU auf fc3
        x = F.relu(self.fc4(x))  # Anwendung von ReLU auf fc4
        x = F.relu(self.fc5(x))  # Anwendung von ReLU auf fc5
        x = self.fc6(x)  # Letzte Fully Connected Schicht ohne Aktivierungsfunktion
        return x  # Rückgabe der Ausgabe

model = SimplePointNet()  # Erzeuge eine Instanz des PointNet-Modells

# Definiere den Optimierer und die Verlustfunktion
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # Adam Optimierer mit Lernrate 0.001 --> bestimmt Geschwindigkeit
criterion = nn.CrossEntropyLoss()  # Berechnet Verlust zwischen Vorhersagen des Modells und den tatsächlichen Labels und optimiert dann das Modell

# Trainingsfunktion
def train(model, dataloader, optimizer, criterion, epochs=10):
    model.train()  # Setze das Modell in den Trainingsmodus
    for epoch in range(epochs): # Schleife über die Anzahl der Epochen (wie oft der gesamte Datensatz durchlaufen wird)
                                # Epoche = komplette Durchlaufzeit des gesamten Datensatzes
        running_loss = 0.0  # Zu Beginn jeder Epoche wird der laufende Verlust auf 0 gestellt, damit nachher der Mittelwert ermittelt werden kann
        for i, (data, labels) in enumerate(dataloader): # Iteriere über den DataLoader, der die Daten in Batches liefert
            optimizer.zero_grad()  # Setze die Gradienten auf Null
            outputs = model(data)  # Berechne die Ausgabe des Modells für die Eingabedaten
            loss = criterion(outputs, labels)  # Berechne den Verlust
            loss.backward() # Führe Backpropagation durch
                            # Backpropagation = Vergleicht Ausgang des neuronalen Netzwerks mit dem erwarteten Ausgang (Label) und berechnet den Fehler
            optimizer.step()  # Aktualisiere die Modellparameter basierend auf den berechneten Gradienten
            running_loss += loss.item()  # Addiere den aktuellen Verlust zum laufenden Verlust

        print(f'Epoch {epoch+1}, Loss: {running_loss/len(dataloader)}')  # Gib den durchschnittlichen Verlust der aktuellen Epoch aus

# Trainiere das Modell
train(model, dataloader, optimizer, criterion)

# Visualisiere die Ergebnisse
vis = Visualizer()  # Erzeugt ein Visualizer-Objekt für die Visualisierung der Punktwolken und Bounding Boxes
lut = LabelLUT()    # Erzeugt ein Label Look-Up Table (LUT), um die Labels zu verwalten
for val in sorted(dataset.split.dataset.label_to_names.keys()): # Iteriert über alle Labels im Dataset und fügt sie dem LUT hinzu
    lut.add_label(val, val) 

pcds = []   # Initialisiert eine leere Liste für die zu visualisierenden Punktwolken-Daten
bboxs = []  # Initialisiert eine leere Liste für die Bounding-Box-Daten

for idx in range(0, 25, 1): # Iteriert über die ersten 25 Datensätze im Testsplit
    data = test_split.get_data(idx) # Ruft die Daten für den aktuellen Index aus dem Testsplit ab
    true_val = data['bounding_boxes']   # Holt die Ground-Truth-Bounding-Box-Daten aus den Daten
    result = pipeline.run_inference(data)   # Führt die Inferenz auf den Daten durch und erhält das Ergebnis der Objekterkennung
    
    pred = {    # Erstellt ein Vorhersage-Objekt mit einem Namen und den Punktwolken-Daten
        "name": 'KITTI_pred' + '_' + str(idx),
        'points': data['point']
    }
    
    pcds.append(pred)   # Fügt das Vorhersage-Objekt zur Liste der Punktwolken-Daten hinzu
    bboxs.append(result[0]) #  Fügt das erste Ergebnis der Bounding Box zur Liste der Bounding-Box-Daten hinzu

vis.visualize([pcds[0]], lut, bounding_boxes=bboxs[0])  # Visualisiert die erste Punktwolke und die zugehörigen Bounding-Boxes
