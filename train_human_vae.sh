torchrun \
    --nproc_per_node=1 main_human_ae.py \
    --accum_iter=8 \
    --output_dir output/ae/ae_d512_m1024 \
    --log_dir output/ae/ae_d512_m1024 \
    --num_workers 4 \
    --point_cloud_size 32768 \
    --qry_pts_size 10000 \
    --batch_size 8 \
    --epochs 1000 \
    --warmup_epochs 1 \
    --lr 1e-4 \
    --pth output/ae/ae_d512_m1024/checkpoint-999.pth \
    --transformer_layers 24 \
    --num_latents 1024

