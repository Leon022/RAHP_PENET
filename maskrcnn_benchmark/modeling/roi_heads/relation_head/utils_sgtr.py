import pickle
import os
import random
import copy
import json
import sys
import time

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn
import numpy as np
from tqdm import tqdm
from .prompters import PromptLearner_v1, PromptLearner_v2, TextEncoder

# Following "Towards Open-vocabulary Scene Graph Generation with Prompt-based Finetuning"
VG150_BASE_OBJ_CATEGORIES = {
    'human': ['boy', 'girl', 'child', 'guy', 'lady', 'man', 'men', 'person', 'people', 'woman', 'kid', 'player', 'skier', 'play', 'skate', 'surf'],
    'animal': ['bear', 'bird', 'cat', 'cow', 'dog', 'elephant', 'giraffe', 'horse', 'sheep', 'zebra', 'animal'],
    'transportation': ['airplane', 'bike', 'boat', 'bus', 'car', 'engine', 'motorbike', 'motorcycle', 'plane', 'skateboard', 'ski', 'surfboard', 'train', 'truck', 'vehicle', 'wheel', 'wing', 'windscreen', 'seat', 'tire', 'windshield'],
    'furniture': ['bed', 'bench', 'chair', 'counter', 'desk', 'drawer', 'handle', 'lamp', 'pillow', 'table', 'cabinet', 'clock', 'curtain', 'shelf', 'light', 'sink', 'toilet'],
    'clothing': ['cap', 'coat', 'glove', 'hat', 'jacket', 'jean', 'pant', 'shirt', 'shoe', 'short', 'sneaker', 'sock', 'tie', 'boot'],
    'food': ['banana', 'fruit', 'pizza', 'glass', 'food', 'orange', 'vegetable'],
    'product': ['bottle', 'bowl', 'fork', 'knife', 'plate', 'pot', 'bag', 'towel', 'umbrella', 'vase', 'tile', 'screen', 'box', 'logo', 'number', 'basket', 'book', 'helmet', 'kite', 'laptop', 'letter', 'paper', 'phone', 'racket', 'seat', 'cup', 'flag'],
    'outdoor': ['beach', 'branch', 'fence', 'flower', 'hill', 'leaf', 'mountain', 'plant', 'rock', 'snow', 'street', 'tree', 'wave', 'railing', 'sidewalk'],
    'buildings': ['board', 'building', 'door', 'roof', 'room', 'sign', 'stand', 'tower', 'trunk', 'wire', 'pole', 'post', 'track', 'house', 'window'],
    'body Part': ['ear', 'eye', 'face', 'hair', 'hand', 'head', 'leg', 'mouth', 'neck', 'nose', 'paw', 'tail', 'arm', 'finger']
}
# BASIC_OBJ_CLASS = list(VG150_BASE_OBJ_CATEGORIES.keys())
BASIC_OBJ_CLASS = ['male', 'female', 'children', 'pets', 'wild animal', 'ground transport', 'water_transport', 'air transport', 'sports equipment', 'seating furniture', 'decorative item', 'table', 'upper body clothing', 'lower body clothing', 'footwear', 'accessory', 'fruit', 'prepared food', 'beverage', 'utensils', 'container', 'textile', 'landscape', 'urban feature', 'plant', 'structure', 'household item', 'head part', 'limb and appendage']
TOTAL_TRIPLET = torch.load("/storage/data/v-liutao/pesudo_label/union_description_after_gpt_filter.pt")


def load_categorical_clip_text_embedding(dataset_name):

    if dataset_name == 'VG':
        with open('/public/home/v-liutao/SGG/cvpods/datasets/vg_motif_anno/vg_cate_info.json', 'r') as f:
            cate_info = json.load(f)
            obj_classes = cate_info["ent_cate"][:-1]
            rel_classes = cate_info["pred_cate"][1:]


    elif dataset_name == 'GQA':
        with open('/mnt/petrelfs/lirongjie/project/cvpods/datasets/gqa/annotations/gqa_cate_metainfo.json', 'r') as f:
            cate_info = json.load(f)
        obj_classes = cate_info['ind_to_classes'][:-1]
        rel_classes = cate_info["ind_to_predicates"][1:]

    elif dataset_name == 'PSG':
        with open('/mnt/petrelfs/lirongjie/project/cvpods/datasets/psg/categories_dict.json', 'r') as f:
            cate_info = json.load(f)
        obj_classes = cate_info['obj']
        rel_classes = cate_info["rel"]

    elif dataset_name == 'OIV6':
        with open('/mnt/petrelfs/lirongjie/project/cvpods/datasets/openimages/open-imagev6/annotations/categories_dict.json', 'r') as f:
            cate_info = json.load(f)
        obj_classes = cate_info['obj']
        rel_classes = cate_info["rel"]

    return obj_classes, rel_classes


class CLIPDynamicClassifierBaseline(nn.Module):
    def __init__(self, cfg, input_dim, clip_model, clip_preprocess):
        super(CLIPDynamicClassifierBaseline, self).__init__()
        
        self.cfg = cfg
        obj_classes, rel_classes = load_categorical_clip_text_embedding(cfg.MODEL.DYHEAD.OV.DATASET_NAME)

        self.clip_model = clip_model
        self.clip_preprocess = clip_preprocess
        self.obj_classes = obj_classes
        self.rel_classes =  rel_classes

        self.cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6)

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07), requires_grad=False)

        # self.text_encoder = TextEncoder_2(clip_model)
        # weight_list = []
        # with torch.no_grad():
        #     print('build clip text emb tmp')
        #     for pred_txt in tqdm(self.rel_classes): # N_p
        #         weight_list_rel = []
        #         obj_classes = self.obj_classes

        #         for sub_text in BASIC_OBJ_CLASS: # N_p
        #             for obj_text in BASIC_OBJ_CLASS:
        #                 trp_templete_w, trp_templete_txt  = build_one_text_embedding(
        #                 [sub_text, pred_txt, obj_text], 
        #                     templates=reduced_templates, text_model=self.text_encoder
        #                 )
        #                 trp_templete_w = trp_templete_w / trp_templete_w.norm(dim=-1, keepdim=True)
        #                 weight_list_rel.append(trp_templete_w)
        #         # trp_templete_w_collect = torch.cat(trp_templete_w_collect, dim=0)
        #         weight_list.append(torch.stack(weight_list_rel))
        # torch.save(weight_list, '/public/home/v-liutao/HOI/VS3_CVPR23/weight_list_29_base_obj.pt')
        # weight_list = torch.load("/storage/data/v-liutao/VS3/embedding/weight_list_150_obj.pt")
        weight_list = torch.load("/public/home/v-liutao/HOI/VS3_CVPR23/weight_list_29_base_obj.pt")

        self.classifier_cache = nn.ParameterDict()
        self.classifier_cache['cls_weight'] = nn.Parameter(torch.stack(weight_list), requires_grad=False) # Num_pred * num_ent^2 * hdim

        if self.cfg.MODEL.DYHEAD.OV.ENABLED:
            seen_cls_weight = []
            for cls_i in range(len(self.rel_classes)):
                if cls_i not in self.cfg.MODEL.DYHEAD.OV.ZS_PREDICATES:
                    seen_cls_weight.append(weight_list[cls_i])
            seen_cls_weight = torch.stack(seen_cls_weight)
            # print(f'seen class weight {seen_cls_weight.shape}')
            self.classifier_cache['cls_weight_train'] = nn.Parameter(seen_cls_weight, requires_grad=False)

    
    def forward(self, rel_hs):
        # assemble the triplets embedding

        all_entity_pairs = list()

        # classification with embedding by matching
        inter_hs = rel_hs

        cate_weights = self.classifier_cache['cls_weight']
        if self.cfg.MODEL.DYHEAD.OV.ENABLED:
            if self.training:
                cate_weights = self.classifier_cache['cls_weight_train']
            else:
                cate_weights = self.classifier_cache['cls_weight']

        # cosine distance
        inter_hs_norm = inter_hs / inter_hs.norm(dim=-1, keepdim=True)
        cate_weights = cate_weights / cate_weights.norm(dim=-1, keepdim=True)
        dis_mat = (inter_hs_norm @ cate_weights.permute(2, 0, 1).reshape(inter_hs_norm.shape[-1], -1)) # num_inst,dim x Num_pred, num_ent, dim => num_inst, Num_pred, num_ent
        class_num = cate_weights.shape[0]
        dis_mat = dis_mat.reshape((dis_mat.shape[0], class_num, -1))

        cls_res = dis_mat.max(-1)[0] # num_inst, Num_pred
        cls_res = cls_res * self.logit_scale.exp()

        return cls_res


class CLIPDynamicClassifierSimple(nn.Module):
    def __init__(self, cfg, input_dim, clip_model, clip_preprocess):
        super(CLIPDynamicClassifierSimple, self).__init__()
        
        self.cfg = cfg
        obj_classes, rel_classes = load_categorical_clip_text_embedding(cfg.MODEL.DYHEAD.OV.DATASET_NAME)

        self.clip_model = clip_model
        self.clip_preprocess = clip_preprocess
        self.obj_classes = obj_classes
        self.rel_classes =  rel_classes

        self.cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6)

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07), requires_grad=False)

        self.tree_type = ''

        self.mask = torch.zeros((50,10,10))
        # for pred_id, pred_txt in enumerate(self.rel_classes):
        #     for sub_id, sub_text in enumerate(BASIC_OBJ_CLASS): # N_p
        #         for obj_id, obj_text in enumerate(BASIC_OBJ_CLASS):
        #             if sub_text + "_" + pred_txt + "_" + obj_text in TOTAL_TRIPLET:
        #                     self.mask[pred_id][sub_id][obj_id] = 1


        # weight_list = torch.load("/storage/data/v-liutao/pesudo_label/for_test/test_aug_weight_list_clip_rel_class_51.pt")
        weight_list = torch.load("/storage/data/v-liutao/VS3/embedding/weight_list_150_obj.pt")

        # # unseen augment
        # tree_weight = torch.load("/storage/data/v-liutao/pesudo_label/for_test/test_aug_tree_weight_clip_rel_class_51.pt")
        # leaf_split_index = torch.load("/storage/data/v-liutao/pesudo_label/for_test/test_aug_leaf_split_index_clip_rel_class_51.pt")
        tree_weight = torch.load("/storage/data/v-liutao/pesudo_label/150_object/tree_weight_list_150_obj.pt")
        leaf_split_index = torch.load("/storage/data/v-liutao/pesudo_label/150_object/leaf_split_index_150_object.pt")

        # self.text_encoder = TextEncoder_2(clip_model)
        # weight_list_ent = []
        # with torch.no_grad():
        #     print('build clip text emb tmp')
        #     for sub_text in tqdm(BASIC_OBJ_CLASS): # N_p
        #         for obj_text in BASIC_OBJ_CLASS: 
        #             trp_templete_w, trp_templete_txt  = build_simple_text_embedding(
        #             [sub_text, obj_text], text_model=self.text_encoder
        #             )
        #             trp_templete_w = trp_templete_w / trp_templete_w.norm(dim=-1, keepdim=True)
        #             weight_list_ent.append(trp_templete_w)
        #     # trp_templete_w_collect = torch.cat(trp_templete_w_collect, dim=0)
        # self.weight_list_ent = torch.stack(weight_list_ent)

        self.mask = self.mask.reshape(50, -1)

        self.classifier_cache = nn.ParameterDict()
        self.classifier_cache['cls_weight'] = nn.Parameter(torch.stack(weight_list), requires_grad=False) # Num_pred * num_ent^2 * hdim
        # self.classifier_cache['cls_weight_tree'] = nn.Parameter(torch.cat(tree_weight, dim=0), requires_grad=False)
        self.cls_weight_tree = tree_weight
        self.leaf_split_index = leaf_split_index

        # classnames = []
        # for pred_id, pred_txt in enumerate(self.rel_classes):
        #     for sub_id, sub_text in enumerate(BASIC_OBJ_CLASS): # N_p
        #         for obj_id, obj_text in enumerate(BASIC_OBJ_CLASS):
        #             classnames.append(f"{sub_text}_{pred_txt}_{obj_text}")

        # self.prompt_learner = PromptLearner_v1(cfg, classnames, clip_model, self.rel_classes)
        # self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        # self.tokenized_prompts_training = self.prompt_learner.tokenized_prompts_training
        # self.text_encoder = TextEncoder(clip_model)
        # for name, param in self.text_encoder.named_parameters():
        #     param.requires_grad_(False)



        if self.cfg.MODEL.DYHEAD.OV.ENABLED:
            tree_weight_train = []
            leaf_split_index_train = []
            seen_cls_weight = []
            # self.mask_train = []
            for cls_i in range(len(self.rel_classes)):
                if cls_i not in self.cfg.MODEL.DYHEAD.OV.ZS_PREDICATES:
                    seen_cls_weight.append(weight_list[cls_i])
            #         self.mask_train.append(self.mask[cls_i])

            position_weight_train, position_leaf_split_train = [], []
            num_index = 0
            for cls_i in range(len(self.rel_classes)): # N_p
                    if cls_i not in self.cfg.MODEL.DYHEAD.OV.ZS_PREDICATES:
                        tree_weight_train.append(tree_weight[cls_i])
                        leaf_split_index_train.append(leaf_split_index[cls_i])


            seen_cls_weight = torch.stack(seen_cls_weight)
            self.classifier_cache['cls_weight_train'] = nn.Parameter(seen_cls_weight, requires_grad=False)
            self.mask_train = self.mask
            # self.classifier_cache['cls_weight_tree_train'] = nn.Parameter(torch.cat(tree_weight_train, dim=0), requires_grad=False)
            self.cls_weight_tree_train = tree_weight_train
            self.leaf_split_index_train = leaf_split_index_train


    
    def forward(self, rel_hs, union_features=None, union_features_adapter=None):
        # classification with embedding by matching
        inter_hs = rel_hs
        # cosine distance
        inter_hs_norm = inter_hs / inter_hs.norm(dim=-1, keepdim=True)

        # if self.training:
        #     tokenized_prompts = self.tokenized_prompts_training
        # else:
        #     tokenized_prompts = self.tokenized_prompts
        # import time
        # st = time.time()
        # prompts = self.prompt_learner()
        # print("Stage 1: ", time.time() - st)
        # st = time.time()
        # text_features = self.text_encoder(prompts, tokenized_prompts)
        # print("Stage 2: ", time.time() - st)
        # text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        cate_weights = self.classifier_cache['cls_weight']
        cate_mask = self.mask
        cate_weights_tree = self.cls_weight_tree
        cate_leaf_split_index = self.leaf_split_index
        if self.cfg.MODEL.DYHEAD.OV.ENABLED:
            if self.training:
                cate_weights = self.classifier_cache['cls_weight_train']
                cate_mask = self.mask_train
                cate_weights_tree = self.cls_weight_tree_train
                cate_leaf_split_index = self.leaf_split_index_train
            else:
                cate_weights = self.classifier_cache['cls_weight']
                cate_mask = self.mask
                cate_weights_tree = self.cls_weight_tree
                cate_leaf_split_index = self.leaf_split_index

        cate_mask = cate_mask.to(inter_hs.device)

        cate_weights = cate_weights / cate_weights.norm(dim=-1, keepdim=True)
        dis_mat = (inter_hs_norm @ cate_weights.permute(2, 0, 1).reshape(inter_hs_norm.shape[-1], -1)) # num_inst,dim x Num_pred, num_ent, dim => num_inst, Num_pred, num_ent
        class_num = cate_weights.shape[0]
        try:
            dis_mat = dis_mat.reshape((dis_mat.shape[0], class_num, -1))
        except Exception as e:
            print(dis_mat.shape)
            import ipdb; ipdb.set_trace()

        del cate_weights
        torch.cuda.empty_cache()

        if union_features_adapter is not None:
            cls_res = self.compute_scores(union_features_adapter, cate_weights_tree, cate_leaf_split_index, class_num, dis_mat)
        else:
            dis_mat_masked = dis_mat

        
        del cate_weights_tree
        torch.cuda.empty_cache()

        cls_res = cls_res * self.logit_scale.exp()
        cls_res = cls_res.permute(1, 0)

        return cls_res
    
    def compute_scores(self, inter_hs, cate_weights_tree, cate_leaf_split_index, class_num, dim_mat):
        inter_hs_norm = inter_hs / inter_hs.norm(dim=-1, keepdim=True)
        dis_mat_tree_sum = []
        for pred_id in range(len(cate_weights_tree)):
            cate_weights_tree_norm = cate_weights_tree[pred_id] / cate_weights_tree[pred_id].norm(dim=-1, keepdim=True)
            cate_weights_tree_norm = cate_weights_tree_norm.to(inter_hs_norm.device)
            dis_mat_tree = (inter_hs_norm @ cate_weights_tree_norm.permute(1, 0).reshape(inter_hs_norm.shape[-1], -1)) # num_inst,dim x Num_pred, num_ent, dim => num_inst, Num_pred, num_ent

            dis_mat_leaf = torch.split(dis_mat_tree, cate_leaf_split_index[pred_id], dim=-1)
            # top 1
            # dis_mat_leaf_max = [torch.max(leaf,dim=-1)[0] for leaf in dis_mat_leaf]
            
            # top K
            topK = 3
            dis_mat_leaf_max = []
            for leaf in dis_mat_leaf:
                if leaf.shape[-1] >= topK:
                    dis_mat_leaf_max.append(torch.topk(leaf,k=topK,dim=-1,largest=True)[0].mean(-1))
                else:
                    dis_mat_leaf_max.append(leaf.mean(-1))

            # top mean
            # dis_mat_leaf_max = []
            # for leaf in dis_mat_leaf:
            #     dis_mat_leaf_max.append(leaf.mean(-1))
            del dis_mat_leaf
            del cate_weights_tree_norm
            torch.cuda.empty_cache()

            dis_mat_leaf_max = torch.stack(dis_mat_leaf_max, dim=-1)

            dis_mat_weighted = (dim_mat[:, pred_id, :] + dis_mat_leaf_max / 2).max(-1)[0]
            dis_mat_tree_sum.append(dis_mat_weighted)
        dis_mat_tree_sum = torch.stack(dis_mat_tree_sum)

        return dis_mat_tree_sum
    

class BLIPDynamicClassifierSimple(nn.Module):
    def __init__(self, cfg, input_dim, clip_model, clip_preprocess):
        super(BLIPDynamicClassifierSimple, self).__init__()
        
        self.cfg = cfg
        obj_classes, rel_classes, obj_text_embed = load_categorical_clip_text_embedding(cfg.MODEL.DYHEAD.OV.DATASET_NAME)

        self.clip_model = clip_model
        self.clip_preprocess = clip_preprocess
        self.obj_text_embed = obj_text_embed # N x dim
        self.obj_classes = obj_classes
        self.rel_classes =  rel_classes

        self.cos = torch.nn.CosineSimilarity(dim=0, eps=1e-6)

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07), requires_grad=False)

        self.tree_type = ''

        self.mask = torch.zeros((51,10,10))


        weight_list = torch.load("/storage/data/v-liutao/pesudo_label/predicate_classifier_weight/weight_list_BLIP_rel_class_51.pt")
        tree_weight = torch.load("/storage/data/v-liutao/pesudo_label/predicate_classifier_weight/tree_weight_BLIP_rel_class_51.pt")
        leaf_split_index = torch.load("/storage/data/v-liutao/pesudo_label/predicate_classifier_weight/leaf_split_index_BLIP_rel_class_51.pt")


        self.mask = self.mask.reshape(51, -1)

        self.classifier_cache = nn.ParameterDict()
        self.classifier_cache['cls_weight'] = nn.Parameter(torch.stack(weight_list), requires_grad=False) # Num_pred * num_ent^2 * hdim
        self.classifier_cache['cls_weight_tree'] = nn.Parameter(torch.cat(tree_weight, dim=0), requires_grad=False)
        self.leaf_split_index = leaf_split_index


    
    def forward(self, rel_hs, union_features=None):
        # classification with embedding by matching
        inter_hs = rel_hs
        # cosine distance
        inter_hs_norm = inter_hs / inter_hs.norm(dim=-1, keepdim=True)


        cate_weights = self.classifier_cache['cls_weight']
        cate_mask = self.mask
        cate_weights_tree = self.classifier_cache['cls_weight_tree']
        cate_leaf_split_index = self.leaf_split_index

        cate_mask = cate_mask.to(inter_hs.device)
        cate_weights_tree = cate_weights_tree.to(inter_hs.device)

        cate_weights = cate_weights / cate_weights.norm(dim=-1, keepdim=True)
        dis_mat = (inter_hs_norm @ cate_weights.permute(2, 0, 1).reshape(inter_hs_norm.shape[-1], -1)) # num_inst,dim x Num_pred, num_ent, dim => num_inst, Num_pred, num_ent
        dis_mat = dis_mat * self.logit_scale.exp()
        class_num = cate_weights.shape[0]
        dis_mat = dis_mat.reshape((dis_mat.shape[0], class_num, -1))


        if self.training:
            dis_mat_masked = dis_mat
        else:
            # tree cls
            dis_mat_tree_union, dis_mat_leaf_union = self.compute_scores(union_features, cate_weights_tree, cate_leaf_split_index, class_num)

            dis_mat_masked = dis_mat + dis_mat_tree_union*0.5
        
        # cate_mask_repeat = cate_mask.view(1, 1, 1, cate_mask.shape[0], cate_mask.shape[1])
        # dis_mat_masked = torch.where(cate_mask_repeat==1, dis_mat_masked, torch.zeros_like(dis_mat_masked)-100)
        cls_res = dis_mat_masked.max(-1)[0] # num_inst, Num_pred

        return cls_res
    
    def compute_scores(self, inter_hs, cate_weights_tree, cate_leaf_split_index, class_num):
        inter_hs_norm = inter_hs / inter_hs.norm(dim=-1, keepdim=True)
        cate_weights_tree = cate_weights_tree / cate_weights_tree.norm(dim=-1, keepdim=True)
        dis_mat_tree = (inter_hs_norm @ cate_weights_tree.permute(1, 0).reshape(inter_hs_norm.shape[-1], -1)) # num_inst,dim x Num_pred, num_ent, dim => num_inst, Num_pred, num_ent
        dis_mat_tree = dis_mat_tree * self.logit_scale.exp()

        dis_mat_leaf = torch.split(dis_mat_tree, cate_leaf_split_index, dim=-1)
        # top 1
        # dis_mat_leaf_max = [torch.max(leaf,dim=-1)[0] for leaf in dis_mat_leaf]
        
        # top K
        topK = 5
        dis_mat_leaf_max = []
        for leaf in dis_mat_leaf:
            if leaf.shape[-1] >= topK:
                dis_mat_leaf_max.append(torch.topk(leaf,k=topK,dim=-1,largest=True)[0].mean(-1))
            else:
                dis_mat_leaf_max.append(leaf.mean(-1))

        # top mean
        # dis_mat_leaf_max = []
        # for leaf in dis_mat_leaf:
        #     dis_mat_leaf_max.append(leaf.mean(-1))

        dis_mat_leaf_max = torch.stack(dis_mat_leaf_max, dim=-1)
        dis_mat_tree_sum = dis_mat_leaf_max.reshape(dis_mat_leaf_max.shape[0],class_num,-1)

        return dis_mat_tree_sum, dis_mat_tree
    

from torch.nn.init import kaiming_uniform_
class Adapter(nn.Module):
    def __init__(self, c_in, reduction=4):
        super(Adapter, self).__init__()
        self.fc = nn.Sequential(
            nn.LayerNorm(c_in),
            nn.Linear(c_in, c_in // reduction, bias=False),
            nn.ReLU(inplace=True),
            # nn.LayerNorm(c_in // reduction),
            nn.Linear(c_in // reduction, c_in, bias=False),
            nn.ReLU(inplace=True)
        )
        
        for linear in self.fc.modules():
            if isinstance(linear, nn.Linear):
                kaiming_uniform_(linear.weight, a=0, nonlinearity='relu')

    def forward(self, x):
        x = self.fc(x)
        return x


def union_pixel(box1, box2, w, h):
    # 寻找左上角和右下角的最小值和最大值
    combined_left = torch.clamp(torch.minimum(box1[:, 0], box2[:, 0]), min=0, max=1)
    combined_top = torch.clamp(torch.minimum(box1[:, 1], box2[:, 1]), min=0, max=1)
    combined_right = torch.clamp(torch.maximum(box1[:, 2], box2[:, 2]), min=0, max=1)
    combined_bottom = torch.clamp(torch.maximum(box1[:, 3], box2[:, 3]), min=0, max=1)

    # 构建并集坐标
    combined_box = torch.cat([combined_left.unsqueeze(-1),
                                combined_top.unsqueeze(-1),
                                combined_right.unsqueeze(-1),
                                combined_bottom.unsqueeze(-1)], dim=-1)
    
    return combined_box

    

def sigmoid_focal_loss(
        inputs, targets, num_boxes, alpha: float = 0.25, gamma: float = 2
):
    """
    Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002.
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
        alpha: (optional) Weighting factor in range (0,1) to balance
                positive vs negative examples. Default = -1 (no weighting).
        gamma: Exponent of the modulating factor (1 - p_t) to
               balance easy vs hard examples.
    Returns:
        Loss tensor
    """
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    return loss.mean(1).sum() / num_boxes
            
@torch.no_grad()
def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    if target.numel() == 0:
        return [torch.zeros([], device=output.device)]
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res

def standardization(features):
    mean = torch.mean(features)
    std = torch.std(features)
    features = (features - mean) / std

    return features

from typing import Optional, List
from torch import nn, Tensor

class TransformerEncoder(nn.Module):

    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src,
                mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        output = src

        for layer in self.layers:
            output = layer(output, src_mask=mask,
                           src_key_padding_mask=src_key_padding_mask, pos=pos)

        if self.norm is not None:
            output = self.norm(output)

        return output


class TransformerDecoder(nn.Module):

    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        output = tgt

        intermediate = []

        for i, layer in enumerate(self.layers):
            if len(query_pos.shape) == 4:
                this_query_pos = query_pos[i]
            else:
                this_query_pos = query_pos
            output = layer(output, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=this_query_pos)
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)

        return output


class TransformerEncoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self,
                     src,
                     src_mask: Optional[Tensor] = None,
                     src_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None):
        q = k = self.with_pos_embed(src, pos)
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

    def forward_pre(self, src,
                    src_mask: Optional[Tensor] = None,
                    src_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None):
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(q, k, value=src2, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(self, src,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)


class TransformerDecoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory,
                     tgt_mask: Optional[Tensor] = None,
                     memory_mask: Optional[Tensor] = None,
                     tgt_key_padding_mask: Optional[Tensor] = None,
                     memory_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None,
                     query_pos: Optional[Tensor] = None):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward_pre(self, tgt, memory,
                    tgt_mask: Optional[Tensor] = None,
                    memory_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt2, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                    tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                                 tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)
    
def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")

def crop_image_by_scale(image, scale_factors):
    """
    裁剪图像为不同比例的区域。
    
    参数:
    image -- PIL.Image格式的图像
    scale_factors -- 裁剪比例列表，例如 [1, 1/2, 1/3, 1/4, 1/5]
    
    返回:
    cropped_images -- 裁剪后的图像列表
    """
    cropped_images = []
    cropped_coords = []
    for scale in scale_factors:
        # 计算裁剪区域的尺寸
        width, height = image.size
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # 计算每个裁剪区域的尺寸
        num_cols = int(np.ceil(width / new_width))
        num_rows = int(np.ceil(height / new_height))
        cell_width = width // num_cols
        cell_height = height // num_rows
        
        # 裁剪图像
        for i in range(num_rows):
            for j in range(num_cols):
                # 计算裁剪区域的起始点和结束点
                start_x = j * cell_width
                start_y = i * cell_height
                end_x = start_x + cell_width
                end_y = start_y + cell_height
                
                # 裁剪图像
                cropped_image = image.crop((start_x, start_y, end_x, end_y))
                cropped_images.append(cropped_image)
                cropped_coords.append(torch.tensor([start_x, start_y, end_x, end_y]))
    
    return cropped_images, cropped_coords

def box_iou(boxlist1, boxlist2):
    """
    Compute the intersection over union of two set of boxes.
    The box order must be (xmin, ymin, xmax, ymax).

    Arguments:
    boxlist1: (tensor) bounding boxes, sized [N,4].
    boxlist2: (tensor) bounding boxes, sized [M,4].

    Returns:
    (tensor) iou, sized [N,M].
    """
    # 计算两个边界框集合的面积
    area1 = (boxlist1[:, 2] - boxlist1[:, 0]) * (boxlist1[:, 3] - boxlist1[:, 1])
    area2 = (boxlist2[:, 2] - boxlist2[:, 0]) * (boxlist2[:, 3] - boxlist2[:, 1])

    # 计算交集的左上角和右下角坐标
    lt = torch.max(boxlist1[:, None, :2], boxlist2[:, :2])  # [N,M,2]
    rb = torch.min(boxlist1[:, None, 2:], boxlist2[:, 2:])  # [N,M,2]

    # 计算交集的宽度和高度
    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]

    # 计算并集的面积
    union = area1[:, None] + area2 - inter

    # 计算IoU
    iou = inter / union

    return iou

from clip import clip

def article(name):
    return "an" if name[0] in "aeiou" else "a"

baseline_templates = [
    "A photo of {article1} {sub_text} and {article2} {obj_text}."
]

simple_reduced_templates = [
    "There is {article} {} in the scene.",
    # "There is the {} in the scene.",
    "A photo of {article} {} in the scene.",
    # "a photo of the {} in the scene.",
    # "a photo of one {} in the scene.",
]

reduced_templates = [
    "A photo of {article} {sub_text} {pred_text} {obj_text} in the scene, you need to focus on the relation: \"{pred_text}\".",
    "A photo of {article} {sub_text} {pred_text} {obj_text} in the scene, please understand the relation: \"{pred_text}\".",
     "A photo of {article} {sub_text} {pred_text} {obj_text}.",
    #  "A photo of {article} {obj_text} {pred_text} {sub_text}.",
    #  "There is {article} {obj_text} {pred_text} {sub_text} in the scene."
    #  "This is {article} {sub_text}."
    #  "This is {article} {obj_text}."
]

def processed_name(name, rm_dot=False):
    # _ for lvis
    # / for obj365
    res = name.replace("_", " ").replace("/", " or ").lower()
    if rm_dot:
        res = res.rstrip(".")
    return res

def build_one_text_embedding(category, templates=reduced_templates, text_model=None):
    run_on_gpu = torch.cuda.is_available()

    if run_on_gpu:
        text_model = text_model.to(torch.device(type='cuda'))
    texts = [
        # template.format(processed_name(category, rm_dot=True), article=article(category))
        template.format(sub_text=str(category[0]), pred_text=str(category[1]), obj_text=str(category[2]), article=article(category[0])) 
        for template in templates
    ]
    
    # if len(class_list[rel_classes.index(category[1])][BASIC_OBJ_CLASS.index(category[0])][BASIC_OBJ_CLASS.index(category[2])]) != 0:
    #     texts += class_list[rel_classes.index(category[1])][BASIC_OBJ_CLASS.index(category[0])][BASIC_OBJ_CLASS.index(category[2])]

    texts = clip.tokenize(texts).long()  # tokenize
    if run_on_gpu:
        texts = texts.cuda()
        
    text_embeddings = text_model(texts)
    text_embeddings /= text_embeddings.norm(dim=-1, keepdim=True)
    text_embedding = text_embeddings.mean(dim=0)
    text_embedding /= text_embedding.norm()
    text_embedding = text_embedding.cpu()

    return text_embedding, texts

def build_baseline_text_embedding(category, templates=simple_reduced_templates, text_model=None):
    run_on_gpu = torch.cuda.is_available()

    if run_on_gpu:
        text_model = text_model.to(torch.device(type='cuda'))
    texts = [
        template.format(processed_name(category, rm_dot=True), article=article(category))
        for template in templates
    ]
    texts = clip.tokenize(texts).long()  # tokenize
    if run_on_gpu:
        texts = texts.cuda()
        
    text_embeddings = text_model(texts)
    text_embeddings /= text_embeddings.norm(dim=-1, keepdim=True)
    text_embedding = text_embeddings.mean(dim=0)
    text_embedding /= text_embedding.norm()
    text_embedding = text_embedding.cpu()

    return text_embedding, texts

def build_simple_text_embedding(category, templates=baseline_templates, text_model=None):
    run_on_gpu = torch.cuda.is_available()

    if run_on_gpu:
        text_model = text_model.to(torch.device(type='cuda'))
    texts = [
        # template.format(processed_name(category, rm_dot=True), article=article(category))
        template.format(sub_text=category[0], obj_text=category[1], article1=article(category[0]), article2=article(category[1])) 
        for template in templates
    ]

    texts = clip.tokenize(texts).long()  # tokenize
    if run_on_gpu:
        texts = texts.cuda()
        
    text_embeddings = text_model(texts)
    text_embeddings /= text_embeddings.norm(dim=-1, keepdim=True)
    text_embedding = text_embeddings.mean(dim=0)
    text_embedding /= text_embedding.norm()
    text_embedding = text_embedding.cpu()

    return text_embedding, texts

class TextEncoder_2(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        clip_model = clip_model.float()
        self.dtype = clip_model.dtype

        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection

        self.token_embedding = clip_model.token_embedding

    def forward(self, text):
        x = self.token_embedding(text).type(self.dtype)  # [batch_size, n_ctx, d_model]

        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ self.text_projection

        return x