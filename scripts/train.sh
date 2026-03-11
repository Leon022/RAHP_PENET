# expcheckpoints3ort PYTHONPATH=/mnt/hdd1/zhanghaonan/code/code_sgg/lib/apex:/mnt/hdd1/zhanghaonan/code/code_sgg/lib/cocoapi:/mnt/hdd1/zhanghaonan/code/code_sgg/PE-Net/Scene-Graph-Benchmark.pytorch-master:$PYTHONPATH

export CUDA_VISIBLE_DEVICES=0
export NUM_GPUS=1
echo "TRAINING Predcls"

MODEL_NAME='8-18-PE-NET_SGDet_OV-RAHP-distillation-weight=0'
# MODEL_NsAME='toy-oi'
mkdir -p /storage/data/v-liutao/PE-NET/checkpoints3/${MODEL_NAME}/
cp ./tools/relation_train_net.py /storage/data/v-liutao/PE-NET/checkpoints3/${MODEL_NAME}/
cp ./maskrcnn_benchmark/modeling/roi_heads/relation_head/roi_relation_predictors.py /storage/data/v-liutao/PE-NET/checkpoints3/${MODEL_NAME}/
cp ./maskrcnn_benchmark/modeling/roi_heads/relation_head/model_transformer.py /storage/data/v-liutao/PE-NET/checkpoints3/${MODEL_NAME}/
cp ./maskrcnn_benchmark/modeling/roi_heads/relation_head/loss.py /storage/data/v-liutao/PE-NET/checkpoints3/${MODEL_NAME}/
cp ./scripts/train.sh /storage/data/v-liutao/PE-NET/checkpoints3/${MODEL_NAME}/
cp ./maskrcnn_benchmark/modeling/roi_heads/relation_head/relation_head.py /storage/data/v-liutao/PE-NET/checkpoints3/${MODEL_NAME}
cp ./maskrcnn_benchmark/modeling/roi_heads/relation_head/utils_sgtr.py /storage/data/v-liutao/PE-NET/checkpoints3/${MODEL_NAME}
cp ./maskrcnn_benchmark/modeling/roi_heads/relation_head/inference.py /storage/data/v-liutao/PE-NET/checkpoints3/${MODEL_NAME}
cp ./maskrcnn_benchmark/modeling/roi_heads/relation_head/sampling.py /storage/data/v-liutao/PE-NET/checkpoints3/${MODEL_NAME}

python3 -m torch.distributed.launch \
  --master_port 8888 --nproc_per_node=${NUM_GPUS} \
  tools/relation_train_net.py \
  --config-file "configs/e2e_relation_X_101_32_8_FPN_1x.yaml" \
  MODEL.ROI_RELATION_HEAD.USE_GT_BOX False \
  MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL False \
  MODEL.ROI_RELATION_HEAD.PREDICT_USE_BIAS True \
  MODEL.ROI_RELATION_HEAD.PREDICTOR PrototypeEmbeddingNetwork \
  DTYPE "float32" \
  SOLVER.IMS_PER_BATCH 8 TEST.IMS_PER_BATCH ${NUM_GPUS} \
  SOLVER.MAX_ITER 60000 SOLVER.BASE_LR 1e-3 \
  SOLVER.SCHEDULE.TYPE WarmupMultiStepLR \
  MODEL.ROI_RELATION_HEAD.BATCH_SIZE_PER_IMAGE 512 \
  SOLVER.STEPS "(28000, 48000)" SOLVER.VAL_PERIOD 5000 \
  SOLVER.CHECKPOINT_PERIOD 10000 GLOVE_DIR ./datasets/vg/ \
  MODEL.PRETRAINED_DETECTOR_CKPT ./checkpoints/pretrained_faster_rcnn/model_final.pth \
  OUTPUT_DIR /storage/data/v-liutao/PE-NET/checkpoints3/${MODEL_NAME} \
  SOLVER.PRE_VAL False \
  SOLVER.GRAD_NORM_CLIP 5.0;


# ./checkpoints/pretrained_faster_rcnn/model_final.pth /public/home/v-liutao/SGG/cvpods/datasets/openimages/detr_oiv6.pth