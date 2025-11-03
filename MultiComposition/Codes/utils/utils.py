import os
import sys
import numpy as np
import cv2
import imageio
import torch
import torch.nn as nn


#! -------------------------------- Process Files --------------------------------

def ignore_pycache(_, filenames):  # 忽略所有名为 __pycache__ 的文件夹
    return [filename for filename in filenames if filename == '__pycache__']