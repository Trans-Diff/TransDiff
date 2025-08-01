python main.py --dir_data DATA_PATH --data_name CLEARGRASP --split_json DATA_JSON_PATH \
     --patch_height 144 --patch_width 256 --gpus 0,1,2,3,4,5,6,7 --loss "1.0*L1+1.0*L2+1.0*DDIM" --epochs 30 \
     --batch_size 128 --max_depth 1.5 --save CLEARGRASP_result\
     --model_name Transdiff_Diffusion --backbone_module swin --backbone_name swin_large_naive_l4w722422k --head_specify DDIMDepthEstimate_Swin_ADDHAHI \
     --lr 0.001 --num_threads 8 --warm_up --weight_decay 0.0001 \


