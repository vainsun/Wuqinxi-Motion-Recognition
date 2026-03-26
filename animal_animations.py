# animal_animations.py
import os
import numpy as np
import math
from PIL import Image
import subprocess
from matplotlib.pyplot import imshow

def generate_animal_animations():
    # 导入Stable Diffusion相关库
    from stable_diffusion_pytorch import pipeline as sd_pipeline
    from stable_diffusion_pytorch import model_loader
    
    # 预加载模型
    print("加载模型...")
    models = model_loader.preload_models('cpu')
    
    # 生成五种动物动效
    generate_crane_animation(sd_pipeline, models)
    generate_tiger_animation(sd_pipeline, models)
    generate_deer_animation(sd_pipeline, models)
    generate_bear_animation(sd_pipeline, models)
    generate_monkey_animation(sd_pipeline, models)
    
    print("所有动物动效生成完成!")

def generate_crane_animation(pipeline, models):
    # Positive prompt
    prompt = "pure color background, no clouds, no sky"
    prompts = [prompt]

    # Negative prompt
    uncond_prompt = "clouds, sky, trees, background, landscape, environment, water, ground, buildings, horizon, anything else"
    uncond_prompts = [uncond_prompt] if uncond_prompt else None

    # Parameters for generation
    device = 'cpu'
    strength = 0.1
    do_cfg = True
    cfg_scale = 10
    height = 512
    width = 512
    sampler = "k_lms"
    n_inference_steps = 10
    frame_count = 22
    move_distance_x = 25
    move_distance_y = -25

    # 使用固定种子
    seed = None

    # 输出文件夹
    output_folder = 'crane_frames'
    if not os.path.isdir(output_folder):
        os.mkdir(output_folder)

    # 载入参考图并转换为RGB格式 
    reference_image_path = 'D:/AI-4-Media-Project-Xuyang-Zhang/reference/crane.png'
    reference_image = Image.open(reference_image_path).convert("RGB")
    input_image_array = [reference_image]

    # 生成帧
    for i in range(frame_count):
        # 调用生成器生成每一帧图像
        image = pipeline.generate(prompts=prompts, uncond_prompts=uncond_prompts,
                          input_images=input_image_array, strength=strength,
                          do_cfg=do_cfg, cfg_scale=cfg_scale,
                          height=height, width=width, sampler=sampler,
                          n_inference_steps=n_inference_steps, seed=seed,
                          models=models, device=device, idle_device='cpu')[0]
        
        # 转换为RGBA模式保留透明背景
        image = image.convert("RGBA")
        datas = image.getdata()

        # 替换黑色背景为透明
        new_data = []
        for item in datas:
            if item[:3] == (0, 0, 0):
                new_data.append((0, 0, 0, 0))  # 设置透明
            else:
                new_data.append(item)
        image.putdata(new_data)

        # 创建一个新的透明图像作为背景
        new_image = Image.new("RGBA", (width, height), (0, 0, 0, 0))

        # 计算每帧仙鹤的位置，慢慢向右上方移动
        x_offset = move_distance_x * i  # 水平方向的缓慢移动
        y_offset = move_distance_y * i  # 垂直方向的缓慢移动

        # 将仙鹤图像粘贴到新背景上
        new_image.paste(image, (x_offset, y_offset), image)

        # 保存生成的帧
        num_str = str(i).zfill(2)
        new_image.save(f'{output_folder}/frame_{num_str}.png', "PNG")
        
        # 将新图像作为下一帧的输入
        input_image_array = [image.convert("RGB")]
    
    # 生成GIF
    subprocess.run([
        'ffmpeg', '-y', '-f', 'image2', '-framerate', '4', 
        '-i', "D:/AI-4-Media-Project-Xuyang-Zhang/crane_frames/frame_%02d.png", 
        '-vf', "palettegen", 'palette.png'
    ])
    
    subprocess.run([
        'ffmpeg', '-y', '-f', 'image2', '-framerate', '4', 
        '-i', "D:/AI-4-Media-Project-Xuyang-Zhang/crane_frames/frame_%02d.png", 
        '-i', 'palette.png', '-lavfi', "paletteuse", '-loop', '1', 'crane_animation.gif'
    ])
    
    print("鸟式动效生成完成!")

def generate_tiger_animation(pipeline, models):
    # Positive prompt
    prompt = "pure color background, no clouds, no sky" 
    prompts = [prompt]

    # Negative prompt
    uncond_prompt = "clouds, sky, trees, background, landscape, environment, water, ground, buildings, horizon, anything else"
    uncond_prompts = [uncond_prompt] if uncond_prompt else None

    # Parameters for generation
    device = 'cpu'
    strength = 0.1
    do_cfg = True
    cfg_scale = 10
    height = 512
    width = 512
    sampler = "k_lms"
    n_inference_steps = 30
    frame_count = 20
    move_distance_x = 3
    move_distance_y = 3

    # 是否使用固定种子
    seed = None

    # 输出文件夹
    output_folder = 'tiger_frames'
    if not os.path.isdir(output_folder):
        os.mkdir(output_folder)

    # 载入参考图并转换为RGB格式
    reference_image_path = 'D:/AI-4-Media-Project-Xuyang-Zhang/reference/tiger small.png'
    reference_image = Image.open(reference_image_path).convert("RGB")
    input_image_array = [reference_image]

    # Generate frames with the tiger zooming in and moving
    for i in range(frame_count):
        image = pipeline.generate(prompts=prompts, uncond_prompts=uncond_prompts,
                          input_images=input_image_array, strength=strength,
                          do_cfg=do_cfg, cfg_scale=cfg_scale,
                          height=height, width=width, sampler=sampler,
                          n_inference_steps=n_inference_steps, seed=seed,
                          models=models, device=device, idle_device='cpu')[0]
        
        # 转换为RGBA模式保留透明背景
        image = image.convert("RGBA")

        # 去除黑色背景，替换为透明
        datas = image.getdata()
        new_data = []
        for item in datas:
            if item[:3] == (0, 0, 0):  # 替换黑色背景为透明
                new_data.append((0, 0, 0, 0))
            else:
                new_data.append(item)
        image.putdata(new_data)

        # 调整放大比例，进一步降低增量
        scale_factor = 1 + (i * 0.01)  # 将放大比例调小为0.02
        resized_image = image.resize(
            (int(width * scale_factor), int(height * scale_factor)),
            Image.LANCZOS
        )

        # 计算老虎图像居中的偏移量并加入水平与垂直移动
        x_offset = (width - resized_image.width) // 2 + move_distance_x * i
        y_offset = (height - resized_image.height) // 2 + move_distance_y * i

        # 创建新的透明背景图像
        new_image = Image.new("RGBA", (width, height), (0, 0, 0, 0))

        # 将放大的老虎图像粘贴到新背景上
        new_image.paste(resized_image, (x_offset, y_offset), resized_image)

        # 保存生成的帧
        num_str = str(i).zfill(2)
        new_image.save(f'{output_folder}/frame_{num_str}.png', "PNG")

        # 将新图像作为下一帧的输入
        input_image_array = [new_image.convert("RGB")]
    
    # 生成GIF
    subprocess.run([
        'ffmpeg', '-y', '-f', 'image2', '-framerate', '4', 
        '-i', "D:/AI-4-Media-Project-Xuyang-Zhang/tiger_frames/frame_%02d.png", 
        '-vf', "palettegen", 'palette.png'
    ])
    
    subprocess.run([
        'ffmpeg', '-y', '-f', 'image2', '-framerate', '4', 
        '-i', "D:/AI-4-Media-Project-Xuyang-Zhang/tiger_frames/frame_%02d.png", 
        '-i', 'palette.png', '-lavfi', "paletteuse", '-loop', '1', 'tiger_animation.gif'
    ])
    
    print("虎式动效生成完成!")

def generate_deer_animation(pipeline, models):
    # Positive prompt
    prompt = "pure color background, no clouds, no sky"  
    prompts = [prompt]

    # Negative prompt
    uncond_prompt = "clouds, sky, trees, background, landscape, environment, water, ground, buildings, horizon, anything else"
    uncond_prompts = [uncond_prompt] if uncond_prompt else None
    
    # Parameters for generation
    device = 'cpu'
    strength = 0.1
    do_cfg = True
    cfg_scale = 10
    height = 512
    width = 512
    sampler = "k_lms"
    n_inference_steps = 30
    frame_count = 12
    move_distance_x = 8

    # 是否使用固定种子
    seed = None

    # 输出文件夹
    output_folder = 'deer_frames'
    if not os.path.isdir(output_folder):
        os.mkdir(output_folder)

    # 载入参考图并转换为RGB格式
    reference_image_path = 'D:/AI-4-Media-Project-Xuyang-Zhang/reference/deer.png'
    reference_image = Image.open(reference_image_path).convert("RGB")
    input_image_array = [reference_image]

    # Generate frames with the deer moving
    for i in range(frame_count):
        image = pipeline.generate(prompts=prompts, uncond_prompts=uncond_prompts,
                          input_images=input_image_array, strength=strength,
                          do_cfg=do_cfg, cfg_scale=cfg_scale,
                          height=height, width=width, sampler=sampler,
                          n_inference_steps=n_inference_steps, seed=seed,
                          models=models, device=device, idle_device='cpu')[0]
        
        # 转换为RGBA模式保留透明背景
        image = image.convert("RGBA")

        # 去除黑色背景，替换为透明
        datas = image.getdata()
        new_data = []
        for item in datas:
            if item[:3] == (0, 0, 0):  # 替换黑色背景为透明
                new_data.append((0, 0, 0, 0))
            else:
                new_data.append(item)
        image.putdata(new_data)

        # 计算鹿图像的偏移量
        x_offset = move_distance_x * i

        # 创建新的透明背景图像
        new_image = Image.new("RGBA", (width, height), (0, 0, 0, 0))

        # 将鹿图像粘贴到新背景上
        new_image.paste(image, (x_offset, 0), image)

        # 保存生成的帧
        num_str = str(i).zfill(2)
        new_image.save(f'{output_folder}/frame_{num_str}.png', "PNG")

        # 将新图像作为下一帧的输入
        input_image_array = [new_image.convert("RGB")]
    
    # 生成GIF
    subprocess.run([
        'ffmpeg', '-y', '-f', 'image2', '-framerate', '4', 
        '-i', "D:/AI-4-Media-Project-Xuyang-Zhang/deer_frames/frame_%02d.png", 
        '-vf', "palettegen", 'palette.png'
    ])
    
    subprocess.run([
        'ffmpeg', '-y', '-f', 'image2', '-framerate', '4', 
        '-i', "D:/AI-4-Media-Project-Xuyang-Zhang/deer_frames/frame_%02d.png", 
        '-i', 'palette.png', '-lavfi', "paletteuse", '-loop', '1', 'deer_animation.gif'
    ])
    
    print("鹿式动效生成完成!")

def generate_bear_animation(pipeline, models):
    # Positive prompt
    prompt = "pure color background, no clouds, no sky"  
    prompts = [prompt]

    # Negative prompt
    uncond_prompt = "clouds, sky, trees, background, landscape, environment, water, ground, buildings, horizon, anything else"
    uncond_prompts = [uncond_prompt] if uncond_prompt else None

    # Parameters for generation
    device = 'cpu'
    strength = 0.1
    do_cfg = True
    cfg_scale = 10
    height = 512
    width = 512
    sampler = "k_lms"
    n_inference_steps = 30
    frame_count = 12
    move_distance_x = 10
    amplitude = 10
    frequency = 2 * math.pi / 10

    # 是否使用固定种子
    seed = None

    # 输出文件夹
    output_folder = 'bear_frames'
    if not os.path.isdir(output_folder):
        os.mkdir(output_folder)

    # 载入参考图
    reference_image_path = 'D:/AI-4-Media-Project-Xuyang-Zhang/reference/bear.png'
    reference_image = Image.open(reference_image_path).convert("RGB")
    input_image_array = [reference_image]

    # Generate frames with the bear moving from left to right with slight oscillations
    for i in range(frame_count):
        y_offset = amplitude * math.sin(frequency * i)  # y轴偏移，sin函数控制上下浮动

        # 生成新的图像
        image = pipeline.generate(prompts=prompts, uncond_prompts=uncond_prompts,
                          input_images=input_image_array, strength=strength,
                          do_cfg=do_cfg, cfg_scale=cfg_scale,
                          height=height, width=width, sampler=sampler,
                          n_inference_steps=n_inference_steps, seed=seed,
                          models=models, device=device, idle_device='cpu')[0]

        # 将生成的图片转换为RGBA模式保留透明背景
        image = image.convert("RGBA")

        # 去除背景（将黑色部分替换为透明）
        datas = image.getdata()
        new_data = []
        for item in datas:
            if item[:3] == (0, 0, 0):  # 替换黑色背景为透明
                new_data.append((0, 0, 0, 0))
            else:
                new_data.append(item)
        image.putdata(new_data)

        # 水平向右移动
        x_offset = move_distance_x * i  # 水平向右移动

        # 创建一个新的透明背景图像
        new_image = Image.new("RGBA", (width, height), (0, 0, 0, 0))

        # 将图像粘贴到新背景上
        new_image.paste(image, (x_offset, int(y_offset)), image)

        # 保存生成的帧
        num_str = str(i).zfill(2)
        new_image.save(f'{output_folder}/frame_{num_str}.png', "PNG")

        # 将新图像作为下一帧的输入
        input_image_array = [new_image.convert("RGB")]
    
    # 生成GIF
    subprocess.run([
        'ffmpeg', '-y', '-f', 'image2', '-framerate', '4', 
        '-i', "D:/AI-4-Media-Project-Xuyang-Zhang/bear_frames/frame_%02d.png", 
        '-vf', "palettegen", 'palette.png'
    ])
    
    subprocess.run([
        'ffmpeg', '-y', '-f', 'image2', '-framerate', '4', 
        '-i', "D:/AI-4-Media-Project-Xuyang-Zhang/bear_frames/frame_%02d.png", 
        '-i', 'palette.png', '-lavfi', "paletteuse", '-loop', '1', 'bear_animation.gif'
    ])
    
    print("熊式动效生成完成!")

def generate_monkey_animation(pipeline, models):
    # Positive prompt
    prompt = "pure color background, no clouds, no sky"  
    prompts = [prompt]

    # Negative prompt
    uncond_prompt = "clouds, sky, trees, background, landscape, environment, water, ground, buildings, horizon, anything else"
    uncond_prompts = [uncond_prompt] if uncond_prompt else None

    # Parameters for generation
    device = 'cpu'
    strength = 0.1
    do_cfg = True
    cfg_scale = 10
    height = 512
    width = 512
    sampler = "k_lms"
    n_inference_steps = 30
    frame_count = 10
    move_distance_x = -15
    move_distance_y = -15
    scale_factor = 0.99

    # 是否使用固定种子
    seed = None

    # 输出文件夹
    output_folder = 'monkey_frames'
    if not os.path.isdir(output_folder):
        os.mkdir(output_folder)

    # 载入参考图
    reference_image_path = 'D:/AI-4-Media-Project-Xuyang-Zhang/reference/monkey.png'
    reference_image = Image.open(reference_image_path).convert("RGB")
    input_image_array = [reference_image]

    # Generate frames with the monkey shrinking and moving to the top left
    for i in range(frame_count):
        # 生成新的图像
        image = pipeline.generate(prompts=prompts, uncond_prompts=uncond_prompts,
                          input_images=input_image_array, strength=strength,
                          do_cfg=do_cfg, cfg_scale=cfg_scale,
                          height=height, width=width, sampler=sampler,
                          n_inference_steps=n_inference_steps, seed=seed,
                          models=models, device=device, idle_device='cpu')[0]

        # 将生成的图片转换为RGBA模式保留透明背景
        image = image.convert("RGBA")

        # 去除背景（将黑色部分替换为透明）
        datas = image.getdata()
        new_data = []
        for item in datas:
            if item[:3] == (0, 0, 0):  # 替换黑色背景为透明
                new_data.append((0, 0, 0, 0))
            else:
                new_data.append(item)
        image.putdata(new_data)

        # 计算猴子逐渐缩小的比例
        scale = scale_factor ** i
        new_size = (max(1,int(width * scale)), max(1,int(height * scale)))
        resized_image = image.resize(new_size, Image.LANCZOS)

        # 计算猴子逐渐移动的位置
        x_offset = width - new_size[0] + move_distance_x * i  # 向左移动
        y_offset = height - new_size[1] + move_distance_y * i  # 向上移动

        # 创建一个新的透明背景图像
        new_image = Image.new("RGBA", (width, height), (0, 0, 0, 0))

        # 将缩小并移动的猴子图像粘贴到新背景上
        new_image.paste(resized_image, (x_offset, y_offset), resized_image)

        # 保存生成的帧
        num_str = str(i).zfill(2)
        new_image.save(f'{output_folder}/frame_{num_str}.png', "PNG")

        # 将新图像作为下一帧的输入
        input_image_array = [new_image.convert("RGB")]
    
    # 生成GIF
    subprocess.run([
        'ffmpeg', '-y', '-f', 'image2', '-framerate', '4', 
        '-i', "D:/AI-4-Media-Project-Xuyang-Zhang/monkey_frames/frame_%02d.png", 
        '-vf', "palettegen", 'palette.png'
    ])
    
    subprocess.run([
        'ffmpeg', '-y', '-f', 'image2', '-framerate', '4', 
        '-i', "D:/AI-4-Media-Project-Xuyang-Zhang/monkey_frames/frame_%02d.png", 
        '-i', 'palette.png', '-lavfi', "paletteuse", '-loop', '1', 'monkey_animation.gif'
    ])
    
    print("猿式动效生成完成!")

if __name__ == "__main__":
    try:
        print("开始生成五禽戏动物动效...")
        generate_animal_animations()
        print("所有动效生成完成!")
    except Exception as e:
        print(f"生成过程中出错: {str(e)}")