"""
PaddleOCR 验证码识别测试脚本
支持单张图片和批量图片测试
"""
from paddleocr import PaddleOCR
import os
import json
import time
import numpy as np
from typing import List, Dict, Optional, Any


def convert_numpy_types(obj: Any) -> Any:
    """
    递归转换numpy类型为Python原生类型，以便JSON序列化
    
    Args:
        obj: 要转换的对象
        
    Returns:
        转换后的对象
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_types(item) for item in obj)
    else:
        return obj


class PaddleOCRTest:
    def __init__(self, lang='en', text_det_thresh=0.2, text_det_box_thresh=0.4,
                 use_textline_orientation=True):
        """
        初始化PaddleOCR测试对象
        
        Args:
            lang: 识别语言，'en'或'ch'
            text_det_thresh: 文本检测阈值
            text_det_box_thresh: 文本框阈值
            use_textline_orientation: 是否启用方向分类
        """
        self.lang = lang
        self.text_det_thresh = text_det_thresh
        self.text_det_box_thresh = text_det_box_thresh
        self.use_textline_orientation = use_textline_orientation
        self.ocr = None
        self._initialize_ocr()
    
    def _initialize_ocr(self):
        """初始化OCR对象"""
        try:
            self.ocr = PaddleOCR(
                use_textline_orientation=self.use_textline_orientation,
                lang=self.lang,
                text_det_thresh=self.text_det_thresh,
                text_det_box_thresh=self.text_det_box_thresh,
                text_recognition_batch_size=1,
                enable_mkldnn=False,
                cpu_threads=4
            )
        except Exception as e:
            print(f"初始化PaddleOCR失败: {e}")
            raise
    
    def recognize_image(self, image_path: str) -> Dict:
        """
        识别单张图片
        
        Args:
            image_path: 图片路径
            
        Returns:
            包含识别结果的字典
        """
        if not os.path.exists(image_path):
            return {
                "error": f"图片文件不存在: {image_path}",
                "recognized_text": "",
                "results": [],
                "processing_time": 0
            }
        
        start_time = time.time()
        
        try:
            # 执行OCR识别
            result = self.ocr.predict(image_path)
            
            processing_time = time.time() - start_time
            
            if not result or not result[0]:
                return {
                    "image_path": image_path,
                    "ocr_library": "paddleocr",
                    "recognized_text": "",
                    "results": [],
                    "processing_time": processing_time
                }
            
            # 解析结果
            ocr_result = result[0]
            dt_polys = ocr_result.get('dt_polys', [])
            rec_texts = ocr_result.get('rec_texts', [])
            rec_scores = ocr_result.get('rec_scores', None)
            
            # 提取所有文本
            all_texts = []
            results = []
            
            for idx, (box_coords, text_content) in enumerate(zip(dt_polys, rec_texts)):
                confidence = rec_scores[idx] if rec_scores is not None and idx < len(rec_scores) else 1.0
                
                # 转换坐标格式
                if hasattr(box_coords, 'tolist'):
                    box_list = box_coords.tolist()
                else:
                    box_list = box_coords
                
                all_texts.append(text_content)
                results.append({
                    "text": text_content,
                    "confidence": round(float(confidence), 4),
                    "bbox": [[round(coord[0], 2), round(coord[1], 2)] for coord in box_list]
                })
            
            # 合并所有识别出的文本
            recognized_text = ' '.join(all_texts)
            
            result_dict = {
                "image_path": image_path,
                "ocr_library": "paddleocr",
                "recognized_text": recognized_text,
                "results": results,
                "processing_time": round(processing_time, 4)
            }
            
            # 转换numpy类型为Python原生类型
            return convert_numpy_types(result_dict)
            
        except Exception as e:
            return {
                "image_path": image_path,
                "ocr_library": "paddleocr",
                "error": str(e),
                "recognized_text": "",
                "results": [],
                "processing_time": time.time() - start_time
            }
    
    def recognize_batch(self, image_paths: List[str], output_file: Optional[str] = None) -> List[Dict]:
        """
        批量识别图片
        
        Args:
            image_paths: 图片路径列表
            output_file: 输出JSON文件路径（可选）
            
        Returns:
            识别结果列表
        """
        results = []
        
        print(f"开始批量识别，共 {len(image_paths)} 张图片...")
        
        for idx, image_path in enumerate(image_paths, 1):
            print(f"[{idx}/{len(image_paths)}] 处理: {image_path}")
            result = self.recognize_image(image_path)
            results.append(result)
            
            if result.get("recognized_text"):
                print(f"  识别结果: {result['recognized_text']}")
            else:
                print(f"  未识别到文本")
        
        # 保存结果到文件
        if output_file:
            os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
            # 转换numpy类型为Python原生类型
            results_to_save = convert_numpy_types(results)
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results_to_save, f, ensure_ascii=False, indent=2)
            print(f"\n结果已保存到: {output_file}")
        
        return results


def main():
    """测试函数"""
    # 创建测试对象
    tester = PaddleOCRTest(lang='en', text_det_thresh=0.2, text_det_box_thresh=0.4)
    
    # 测试单张图片
    test_image = "screenshot_20251119_224119.png"
    if os.path.exists(test_image):
        print(f"测试图片: {test_image}")
        result = tester.recognize_image(test_image)
        print(f"识别结果: {result['recognized_text']}")
        print(f"处理时间: {result['processing_time']}秒")
    else:
        print(f"测试图片不存在: {test_image}")


if __name__ == "__main__":
    main()

