"""
EasyOCR 验证码识别测试脚本
支持单张图片和批量图片测试
"""
import easyocr
import os
import json
import time
from typing import List, Dict, Optional


class EasyOCRTest:
    def __init__(self, languages=['en'], gpu=False):
        """
        初始化EasyOCR测试对象
        
        Args:
            languages: 识别语言列表，如['en']或['ch_sim', 'en']
            gpu: 是否使用GPU
        """
        self.languages = languages
        self.gpu = gpu
        self.reader = None
        self._initialize_reader()
    
    def _initialize_reader(self):
        """初始化EasyOCR Reader对象"""
        try:
            print(f"初始化EasyOCR，语言: {self.languages}, GPU: {self.gpu}")
            self.reader = easyocr.Reader(self.languages, gpu=self.gpu)
            print("EasyOCR初始化完成")
        except Exception as e:
            print(f"初始化EasyOCR失败: {e}")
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
            results = self.reader.readtext(image_path)
            
            processing_time = time.time() - start_time
            
            # 解析结果
            recognized_texts = []
            formatted_results = []
            
            for result in results:
                # EasyOCR返回格式: (bbox, text, confidence)
                bbox, text, confidence = result
                
                recognized_texts.append(text)
                formatted_results.append({
                    "text": text,
                    "confidence": round(float(confidence), 4),
                    "bbox": [[round(coord[0], 2), round(coord[1], 2)] for coord in bbox]
                })
            
            # 合并所有识别出的文本
            recognized_text = ' '.join(recognized_texts)
            
            return {
                "image_path": image_path,
                "ocr_library": "easyocr",
                "recognized_text": recognized_text,
                "results": formatted_results,
                "processing_time": round(processing_time, 4)
            }
            
        except Exception as e:
            return {
                "image_path": image_path,
                "ocr_library": "easyocr",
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
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"\n结果已保存到: {output_file}")
        
        return results


def main():
    """测试函数"""
    # 创建测试对象
    tester = EasyOCRTest(languages=['en'], gpu=False)
    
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

