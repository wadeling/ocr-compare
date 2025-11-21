from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
import numpy as np
import cv2

def preprocess_image_for_captcha(image_path, output_dir='./ocr_results/', method='enhanced'):
    """
    图像预处理函数，针对验证码识别优化
    支持多种预处理方法
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取图像
    img = cv2.imread(image_path)
    if img is None:
        # 如果cv2读取失败，尝试用PIL读取
        pil_img = Image.open(image_path)
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    
    if method == 'enhanced':
        # 方法1: 增强预处理（灰度化 + 对比度增强 + 二值化 + 去噪）
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 对比度增强
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # 二值化（自适应阈值）
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 去噪
        denoised = cv2.fastNlMeansDenoising(binary, None, 10, 7, 21)
        
        processed_img = denoised
        
    elif method == 'simple':
        # 方法2: 简单预处理（灰度化 + 二值化）
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        processed_img = binary
        
    elif method == 'adaptive':
        # 方法3: 自适应二值化
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY, 11, 2)
        processed_img = binary
        
    elif method == 'morphology':
        # 方法4: 形态学处理（去噪 + 增强字符）
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 形态学操作：去除小噪点
        kernel = np.ones((2, 2), np.uint8)
        processed_img = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        processed_img = cv2.morphologyEx(processed_img, cv2.MORPH_OPEN, kernel)
        
    elif method == 'upscale':
        # 方法5: 放大图像 + 增强
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # 放大2倍
        upscaled = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        # 对比度增强
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(upscaled)
        # 二值化
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        processed_img = binary
        
    else:
        # 默认：只做灰度化
        processed_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 保存预处理后的图像
    preprocessed_path = os.path.join(output_dir, f'preprocessed_{method}.png')
    cv2.imwrite(preprocessed_path, processed_img)
    print(f"预处理图像已保存: {preprocessed_path} (方法: {method})")
    
    return preprocessed_path

def paddleocr_demo_v3(image_path, output_dir='./ocr_results/', 
                      lang='en', text_det_thresh=0.2, text_det_box_thresh=0.4,
                      use_textline_orientation=True, preprocess_method=None):
    """
    适用于 PaddleOCR 3.3.1 版本的OCR识别函数
    支持图像预处理以提升验证码识别效果
    """
    import os
    import json
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # 如果指定了预处理方法，先对图像进行预处理
        actual_image_path = image_path
        if preprocess_method:
            print(f"使用预处理方法: {preprocess_method}")
            actual_image_path = preprocess_image_for_captcha(image_path, output_dir, preprocess_method)
        
        # 关键：初始化OCR对象，使用适用于v3版本的参数，优化验证码识别
        ocr = PaddleOCR(
            use_textline_orientation=use_textline_orientation,  # 启用文本行方向分类，处理旋转文本（验证码可能旋转）
            lang=lang,                        # 使用英文模型（更适合数字和英文字母验证码）
            # 检测参数优化：降低阈值以捕获更小的文本区域（如验证码）
            text_det_thresh=text_det_thresh,              # 文本检测阈值（降低以更敏感地检测小文本）
            text_det_box_thresh=text_det_box_thresh,          # 文本框阈值（降低以保留更多候选框）
            # 识别参数优化：针对验证码等小文本优化
            text_recognition_batch_size=1,    # 小批量识别，适合验证码（新版本参数名）
            # 性能优化参数
            enable_mkldnn=False,              # 某些情况下可提升性能
            cpu_threads=4                     # CPU线程数
        )
        
        # 执行OCR识别
        # 使用predict方法（新版本推荐的方法）
        result = ocr.predict(actual_image_path)
        
        # 处理识别结果
        if not result or not result[0]:
            print("未在图片中检测到文本。")
            return None
        
        # 解析结果
        # predict()方法返回的是字典格式，包含dt_polys（文本框）和rec_texts（识别文本）
        ocr_result = result[0]  # 获取第一张图片的结果（如果传入了多张图片，result会是列表）
        
        # 提取文本框和文本
        dt_polys = ocr_result.get('dt_polys', [])  # 文本框坐标列表
        rec_texts = ocr_result.get('rec_texts', [])  # 识别出的文本列表
        
        if not dt_polys or not rec_texts:
            print("未在图片中检测到文本。")
            return None
        
        # 检查是否有置信度分数
        rec_scores = ocr_result.get('rec_scores', None)
        
        extracted_texts = []
        all_data_for_save = []
        
        print("识别到的文本内容：")
        for line_idx, (box_coords, text_content) in enumerate(zip(dt_polys, rec_texts)):
            # 获取置信度（如果有的话）
            confidence_score = rec_scores[line_idx] if rec_scores is not None and line_idx < len(rec_scores) else 1.0
            
            # 将numpy数组转换为列表
            if hasattr(box_coords, 'tolist'):
                box_coords_list = box_coords.tolist()
            else:
                box_coords_list = box_coords
            
            extracted_texts.append(text_content)
            current_line_data = {
                "line_number": line_idx + 1,
                "text": text_content,
                "confidence": round(confidence_score, 4),
                "box_coordinates": [[round(coord[0], 2), round(coord[1], 2)] for coord in box_coords_list]
            }
            all_data_for_save.append(current_line_data)
            
            print(f"行 {line_idx+1}: {text_content} (置信度: {confidence_score:.4f})")
        
        # 保存详细的文本结果到JSON文件
        json_output_path = os.path.join(output_dir, 'detailed_result.json')
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(all_data_for_save, f, ensure_ascii=False, indent=2)
        
        # 保存纯文本
        txt_output_path = os.path.join(output_dir, 'pure_text.txt')
        with open(txt_output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(extracted_texts))
        
        # 尝试生成可视化结果（带文本框的图像）
        try:
            image = Image.open(image_path).convert('RGB')
            draw = ImageDraw.Draw(image)
            
            # 尝试加载字体，如果失败则使用默认字体
            try:
                # 尝试使用系统字体（macOS）
                font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
            except:
                try:
                    # 尝试使用其他常见字体
                    font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 20)
                except:
                    # 使用默认字体
                    font = ImageFont.load_default()
            
            # 使用之前提取的dt_polys和rec_texts
            boxes = dt_polys
            texts = rec_texts
            scores = rec_scores if rec_scores is not None else [1.0] * len(texts)
            
            # 绘制每个文本框和文本
            for box, text, score in zip(boxes, texts, scores):
                # 将numpy数组转换为列表（如果需要）
                if hasattr(box, 'tolist'):
                    box_list = box.tolist()
                else:
                    box_list = box
                
                # 绘制文本框（多边形）
                draw.polygon([tuple(coord) for coord in box_list], outline='red', width=2)
                
                # 在文本框上方绘制文本和置信度
                # 使用第一个点的坐标作为文本位置
                text_pos = (int(box_list[0][0]), int(box_list[0][1]) - 25)
                text_with_score = f"{text} ({score:.2f})"
                # 绘制文本背景
                bbox = draw.textbbox(text_pos, text_with_score, font=font)
                draw.rectangle(bbox, fill='yellow', outline='red')
                # 绘制文本
                draw.text(text_pos, text_with_score, fill='black', font=font)
            
            vis_output_path = os.path.join(output_dir, 'visualization.jpg')
            image.save(vis_output_path)
            print(f"可视化结果已保存至: {vis_output_path}")
            
        except Exception as e:
            print(f"生成可视化结果时遇到问题: {e}。跳过可视化步骤。")
        
        print(f"\n文本详情已保存至: {json_output_path}")
        print(f"纯文本结果已保存至: {txt_output_path}")
        print(f"共识别出 {len(extracted_texts)} 段文本。")
        
        return {
            'texts': extracted_texts,
            'detailed_data': all_data_for_save,
            'json_file': json_output_path,
            'text_file': txt_output_path
        }
        
    except Exception as e:
        print(f"OCR处理过程中发生错误: {str(e)}")
        return None

def test_captcha_recognition(image_path, target_captcha="5163"):
    """
    自动测试不同参数组合和预处理方法，直到识别出目标验证码
    """
    # 定义预处理方法列表
    preprocess_methods = [None, 'enhanced', 'simple', 'adaptive', 'morphology', 'upscale']
    
    # 定义要测试的参数组合
    test_configs = [
        # 配置1: 英文模型，低阈值
        {'lang': 'en', 'text_det_thresh': 0.15, 'text_det_box_thresh': 0.3, 'use_textline_orientation': True},
        # 配置2: 英文模型，极低阈值
        {'lang': 'en', 'text_det_thresh': 0.1, 'text_det_box_thresh': 0.25, 'use_textline_orientation': True},
        # 配置3: 英文模型，超低阈值
        {'lang': 'en', 'text_det_thresh': 0.05, 'text_det_box_thresh': 0.2, 'use_textline_orientation': True},
        # 配置4: 中文模型，低阈值
        {'lang': 'ch', 'text_det_thresh': 0.15, 'text_det_box_thresh': 0.3, 'use_textline_orientation': True},
        # 配置5: 中文模型，极低阈值
        {'lang': 'ch', 'text_det_thresh': 0.1, 'text_det_box_thresh': 0.25, 'use_textline_orientation': True},
    ]
    
    print(f"开始自动测试，目标验证码: {target_captcha}\n")
    print("=" * 60)
    
    test_count = 0
    total_tests = len(test_configs) * len(preprocess_methods)
    
    for preprocess_method in preprocess_methods:
        for config in test_configs:
            test_count += 1
            print(f"\n【测试 {test_count}/{total_tests}】")
            print(f"预处理方法: {preprocess_method or '无'}")
            print(f"参数: lang={config['lang']}, det_thresh={config['text_det_thresh']}, "
                  f"box_thresh={config['text_det_box_thresh']}, orientation={config['use_textline_orientation']}")
            print("-" * 60)
            
            try:
                result = paddleocr_demo_v3(
                    image_path, 
                    output_dir='./ocr_results/',
                    preprocess_method=preprocess_method,
                    **config
                )
                
                if result and result.get('texts'):
                    # 检查所有识别出的文本，看是否包含目标验证码
                    all_text = ' '.join(result['texts'])
                    print(f"\n识别到的所有文本: {all_text}")
                    
                    # 检查是否包含完整的验证码
                    if target_captcha in all_text:
                        print(f"\n✅ 成功！找到验证码 '{target_captcha}'")
                        print(f"最佳配置: {config}")
                        print(f"最佳预处理方法: {preprocess_method or '无'}")
                        return result, {**config, 'preprocess_method': preprocess_method}
                    
                    # 检查是否包含验证码的部分字符（用于调试）
                    captcha_chars = set(target_captcha)
                    found_chars = set()
                    for text in result['texts']:
                        for char in captcha_chars:
                            if char in text:
                                found_chars.add(char)
                    
                    if found_chars:
                        print(f"部分匹配: 找到字符 {''.join(sorted(found_chars))} (目标: {target_captcha})")
                
            except Exception as e:
                print(f"配置测试失败: {e}")
                continue
    
    print("\n" + "=" * 60)
    print("所有配置测试完成，未找到完整验证码")
    return None, None

# 使用示例
if __name__ == "__main__":
    # 请将此处路径替换为您的实际图片路径
    #your_image_path = "resume_2025-11-11T06-04-01_001.png" 

    # liuchunying
    #your_image_path = "resume_2025-11-09T05-32-01_003.jpg" 
    
    # capture
    your_image_path = "screenshot_20251119_224119.png" 

    # 自动测试不同参数组合
    result, best_config = test_captcha_recognition(your_image_path, target_captcha="5163")
    
    if result:
        print("\n" + "=" * 60)
        print("OCR识别成功完成！")
        print("识别出的所有文本内容：")
        for idx, text in enumerate(result['texts']):
            print(f"{idx+1}. {text}")
    else:
        print("\n尝试手动调整参数或使用图像预处理方法")
