import os
os.environ["CUDA_VISIBLE_DEVICES"] = '0'
import ttach as tta
import multiprocessing.pool as mpp
import multiprocessing as mp
import time
import argparse
import torch
import numpy as np
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import ndimage  # 用于高斯模糊和平滑插值
import os
from pathlib import Path
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from segment_anything import sam_model_registry
from importlib import import_module
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from tools.metric import Evaluator
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from remote_dataset.GID import *


import random
from matplotlib.colors import ListedColormap  # 导入自定义色卡工具

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


    
# Potsdam和Vaihingen数据集
def label2rgb(mask): 
    h, w = mask.shape[0], mask.shape[1]
    mask_rgb = np.zeros(shape=(h, w, 3), dtype=np.uint8)
    mask_convert = mask[np.newaxis, :, :]

    

    mask_rgb[np.all(mask_convert == 0, axis=0)] = [255, 255, 255]
    mask_rgb[np.all(mask_convert == 1, axis=0)] = [0, 0, 255]
    mask_rgb[np.all(mask_convert == 2, axis=0)] = [0, 255, 255]
    mask_rgb[np.all(mask_convert == 3, axis=0)] = [255, 255, 0]
    mask_rgb[np.all(mask_convert == 4, axis=0)] = [0, 255, 0]
    mask_rgb[np.all(mask_convert == 5, axis=0)] = [255, 0, 0]
    mask_rgb = cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR)
    return mask_rgb

def accuracy(pred, label):
    valid = (label >= 0)
    acc_sum = (valid * (pred == label)).sum()
    valid_sum = valid.sum()
    acc = float(acc_sum) / (valid_sum + 1e-10)
    return acc, valid_sum

def img_writer(inp):
    (mask,  mask_id, rgb) = inp
    if rgb:
        mask_name_tif = mask_id + '.png'
        mask_tif = label2rgb(mask)
        cv2.imwrite(mask_name_tif, mask_tif)
    else:
        mask_png = mask.astype(np.uint8)
        mask_name_png = mask_id + '.png'
        cv2.imwrite(mask_name_png, mask_png)

def norm_gray(x, out_range=(0, 255)):
    # x=x*(x>0)
    domain = np.min(x), np.max(x)
    y = (x - (domain[1] + domain[0]) / 2) / (domain[1] - domain[0] + 1e-10)
    y = y * (out_range[1] - out_range[0]) + (out_range[1] + out_range[0]) / 2
    return y.astype('uint8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=None, help='The config file provided by the trained model')
    parser.add_argument("--rgb", help="whether output rgb images", action='store_true')
    parser.add_argument('--output_dir', type=str, default='dir')
    parser.add_argument('--dataset', type=str,
                    default='potsdam', help='dataset_name')
    parser.add_argument("-t", "--tta", help="Test time augmentation.", default="d4", choices=[None, "d4", "lr"])
    parser.add_argument('--num_classes', type=int,
                    default=len(GID_CLASSES), help='output channel of network')
    parser.add_argument('--img_size', type=int, default=256, help='Input image size of the network')

    parser.add_argument('--batch_size', type=int,
                    default=1, help='batch_size per gpu')
    parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
    parser.add_argument('--is_savenii', action='store_true', help='Whether to save results during inference')
    parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
    parser.add_argument('--ckpt', type=str, default='dir',
                        help='Pretrained checkpoint')
    parser.add_argument('--my_ckpt', type=str,
                        default='dir',
                        help='The checkpoint from LoRA')
    # parser.add_argument('--my_ckpt', type=str,
    #                     default='dir.pth',
    #                     help='The checkpoint from LoRA')
    parser.add_argument('--vit_name', type=str, default='vit_b', help='Select one vit model')

    parser.add_argument('--module', type=str, default='my_sam_LST')
    args = parser.parse_args()
    seed_everything(42)
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)


    pkg = import_module(args.module)
    model = torch.nn.DataParallel(pkg.SAM_LST()).cuda()

    with open(args.my_ckpt, "rb") as f:
            state_dict = torch.load(f)
 

    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = f"module.{k}"  # 添加前缀
        new_state_dict[new_key] = v
    # 加载修改后的权重
    model.load_state_dict(new_state_dict)

    model.eval()
    evaluator = Evaluator(num_class=args.num_classes)
    evaluator.reset()
    '''if args.tta == "lr":
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip()
            ]
        )
        model = tta.SegmentationTTAWrapper(model, transforms)
    elif args.tta == "d4":
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip(),
                tta.Rotate90(angles=[90]),
                tta.Scale(scales=[0.5, 0.75, 1.0, 1.25, 1.5], interpolation='bicubic', align_corners=False)
            ]
        )
        model = tta.SegmentationTTAWrapper(model, transforms)'''
   
    test_dataset = GID.Loader('dir', 'test', sliding_crop=False,
                             crop_nums=1000, random_flip=False,
                             size_context=256 * 3, size_local=256)

    info_txt_path = os.path.join(args.output_dir, 'info.txt')
    f = open(info_txt_path, 'w+')



    with torch.no_grad():
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            num_workers=4,
            pin_memory=True,
            drop_last=False,
        )
        results = []
        if args.num_classes > 1:
            multimask_output = True
        else:
            multimask_output = False


        t0 = time.time()
        num=1
        for input in tqdm(test_loader):
            # raw_prediction NxCxHxW
            # raw_predictions, feats = model(input[0].cuda(), multimask_output, args.img_size)

            raw_predictions,x_dense_classifier = model(input[0].cuda(), multimask_output, args.img_size)

        
            image_ids = input[2]
          
            masks_true = input[1]

       
            feat = raw_predictions['masks'].squeeze(0)  # shape=(6,256,256)
            if int(image_ids[0]) % 15==0:
                model_output_list.append(feat)

            raw_predictions = nn.Softmax(dim=1)(raw_predictions['masks'])
            predictions = raw_predictions.argmax(dim=1)
            predictions = raw_predictions.argmax(dim=1)

        
            for i in range(raw_predictions.shape[0]):
                mask = predictions[i].cpu().numpy()

              
             
               
                acc, _ = accuracy(mask, mask_gt)

                print('Eval num %s/%s, Acc %.2f' % (str(image_ids[0]), len(test_loader), acc * 100))
                f.write('Eval num %s/%s, Acc %.2f\n' % (str(image_ids[0]), len(test_loader), acc * 100))
              
                evaluator.add_batch(pre_image=mask, gt_image=masks_true[i].cpu().numpy())
            
                
                mask_name = i
                
                
                # # 假设我们有一个特征图output，其形状为(batch_size, channels, height, width)
                # output = ...
                # # 将特征图转换为PIL Image对象
                # transform = transforms.ToPILImage()
                # img = transform(feat)
                # # 保存图片文件
                # img.save('feat1/output_{}.png'.format(mask_name))
                # save_image(img, 'output_{}.png'.format(mask_name))
                #
                pred_color = GID.Index2Color(mask)

                pred_name = os.path.join(args.output_dir, '%s.png' % image_ids[0])
                io.imsave(pred_name, pred_color)
   
                results.append((mask, str(args.output_dir + str(mask_name)), args.rgb))
                num+=1

   

    t1 = time.time()
    img_infer_time = t1 - t0
    print('images inference spends: {} FPS'.format(len(test_loader)/img_infer_time))
    iou_per_class = evaluator.Intersection_over_Union()
    f1_per_class = evaluator.F1()
    OA = evaluator.OA()
    for class_name, class_iou, class_f1 in zip(GID_CLASSES, iou_per_class, f1_per_class):
        print('F1_{}:{}, IOU_{}:{}'.format(class_name, class_f1, class_name, class_iou))
    if args.dataset == "vaihingen" or args.dataset == "potsdam": 
        print('F1:{}, mIOU:{}, OA:{}'.format(np.nanmean(f1_per_class[:-1]), np.nanmean(iou_per_class[:-1]), OA))
    else:
        print('F1:{}, mIOU:{}, OA:{}'.format(np.nanmean(f1_per_class), np.nanmean(iou_per_class), OA))
    t0 = time.time()
    mpp.Pool(processes=mp.cpu_count()).map(img_writer, results)
    t1 = time.time()
    img_write_time = t1 - t0
    print('images writing spends: {} s'.format(img_write_time))

   
if __name__ == "__main__":
    main()
