import torch
import numpy as np
from PIL import Image
import os
import config
from app.model import Generator

class GANEngine:
    def __init__(self):
        self.device=torch.device(config.DEVICE)
        self.mode="REAL_GAN"

        self.model=Generator(nz=100, ngf=64, nc=3).to(self.device)

        self.load_weights()
    def load_weights(self):
        weights_path=os.path.join(config.BASE_DIR,"models","dcgan_weights.path")
        if os.path.exists(weights_path):
            print(f" Loading Trained Weights from {weights_path} ")
            try:
                state_dict=torch.load(weights_path,
                map_location=self.device)
                self.model.load_state_dict(state_dict)
            except Exception as e:
                print(f" Error Loading Weights ,{e}")
                
        else:
            print("No weights file found. Running with RANDOM WEIGHTS (Untrained Model).")
            self.model.apply(self.weights_init)
    def weights_init(self,m):
        classname=m.__class__.__name__
        if classname.find("Conv")!=-1:
            torch.nn.init.normal_(m.weight.data,0.0,0.02)
        elif classname.find("BatchNorm")!=-1:
            torch.nn.init.normal_(m.weight.data,1.0,0.02)
            torch.nn.init.constant_(m.bias.data,0)