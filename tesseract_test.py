"""
Tesseract OCR 验证码识别测试脚本
支持单张图片和批量图片测试
支持不同的PSM模式（Page Segmentation Mode）
"""
import pytesseract
from PIL import Image
import os
import json
import time
from typing import List, Dict, Optional


class TesseractOCRTest:
    def __init__(self, lang='eng', psm=7, oem=3):
        """
        初始化Tesseract OCR测试对象
        
        Args:
            lang: 识别语言，如'eng'或'chi_sim'
            psm: Page Segmentation Mode (PSM)
                0 = Orientation and script detection (OSD) only.
                1 = Automatic page segmentation with OSD.
                2 = Automatic page segmentation, but no OSD, or OCR.
                3 = Fully automatic page segmentation, but no OSD. (Default)
                4 = Assume a single column of text of variable sizes.
                5 = Assume a single uniform block of vertically aligned text.
                6 = Assume a single uniform block of text.
                7 = Treat the image as a single text line.
                8 = Treat the image as a single word.
                9 = Treat the image as a single word in a circle.
                10 = Treat the image as a single character.
                11 = Sparse text. Find as much text as possible in no particular order.
                12 = Sparse text with OSD.
                13 = Raw line. Treat the image as a single text line, bypassing hacks that are Tesseract-specific.
            oem: OCR Engine Mode
                0 = Legacy engine only.
                1 = Neural nets LSTM engine only.
                2 = Legacy + LSTM engines.
                3 = Default, based on what is available.
        """
        self.lang = lang
        self.psm = psm
        self.oem = oem
        
        # 检查tesseract是否可用
        try:
            pytesseract.get_tesseract_version()
        except Exception as e:
            print(f"警告: Tesseract可能未正确安装: {e}")
            print("请确保已安装Tesseract OCR并配置了环境变量")
    
    def recognize_image(self, image_path: str, psm: Optional[int] = None) -> Dict:
        """
        识别单张图片
        
        Args:
            image_path: 图片路径
            psm: 可选的PSM模式（覆盖初始化时的设置）
            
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
            # 读取图片
            image = Image.open(image_path)
            
            # 使用指定的PSM模式
            used_psm = psm if psm is not None else self.psm
            
            # 配置tesseract参数
            custom_config = f'--oem {self.oem} --psm {used_psm} -l {self.lang}'
            
            # 获取详细识别结果（包含坐标和置信度）
            data = pytesseract.image_to_data(image, lang=self.lang, config=custom_config, output_type=pytesseract.Output.DICT)
            
            # 获取简单文本结果
            text = pytesseract.image_to_string(image, lang=self.lang, config=custom_config).strip()
            
            processing_time = time.time() - start_time
            
            # 解析详细结果
            results = []
            recognized_texts = []
            
            n_boxes = len(data['text'])
            for i in range(n_boxes):
                word_text = data['text'][i].strip()
                conf = int(data['conf'][i])
                
                if word_text and conf > 0:  # 只处理有文本且置信度大于0的结果
                    x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                    
                    recognized_texts.append(word_text)
                    results.append({
                        "text": word_text,
                        "confidence": round(conf / 100.0, 4),  # 转换为0-1范围
                        "bbox": [
                            [x, y],
                            [x + w, y],
                            [x + w, y + h],
                            [x, y + h]
                        ]
                    })
            
            # 如果没有详细结果，使用简单文本结果
            if not recognized_texts and text:
                recognized_texts = [text]
                results.append({
                    "text": text,
                    "confidence": 1.0,
                    "bbox": []
                })
            
            recognized_text = ' '.join(recognized_texts) if recognized_texts else text
            
            return {
                "image_path": image_path,
                "ocr_library": "tesseract",
                "recognized_text": recognized_text,
                "results": results,
                "processing_time": round(processing_time, 4),
                "psm_mode": used_psm
            }
            
        except Exception as e:
            return {
                "image_path": image_path,
                "ocr_library": "tesseract",
                "error": str(e),
                "recognized_text": "",
                "results": [],
                "processing_time": time.time() - start_time
            }
    
    def recognize_batch(self, image_paths: List[str], output_file: Optional[str] = None,
                       psm: Optional[int] = None) -> List[Dict]:
        """
        批量识别图片
        
        Args:
            image_paths: 图片路径列表
            output_file: 输出JSON文件路径（可选）
            psm: 可选的PSM模式（覆盖初始化时的设置）
            
        Returns:
            识别结果列表
        """
        results = []
        
        print(f"开始批量识别，共 {len(image_paths)} 张图片...")
        
        for idx, image_path in enumerate(image_paths, 1):
            print(f"[{idx}/{len(image_paths)}] 处理: {image_path}")
            result = self.recognize_image(image_path, psm=psm)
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
    
    def test_multiple_psm(self, image_path: str, psm_modes: List[int] = None) -> Dict:
        """
        测试多个PSM模式，找出最佳结果
        
        Args:
            image_path: 图片路径
            psm_modes: 要测试的PSM模式列表，默认测试常用模式
            
        Returns:
            包含所有PSM模式结果的字典
        """
        if psm_modes is None:
            psm_modes = [6, 7, 8, 10, 11, 13]  # 常用的PSM模式
        
        results = {}
        
        print(f"测试多个PSM模式: {psm_modes}")
        
        for psm in psm_modes:
            print(f"测试PSM模式 {psm}...")
            result = self.recognize_image(image_path, psm=psm)
            results[f"psm_{psm}"] = result
        
        return results


def main():
    """测试函数"""
    # 创建测试对象（PSM 7适合单行文本，如验证码）
    tester = TesseractOCRTest(lang='eng', psm=7, oem=3)
    
    # 测试单张图片
    test_image = "screenshot_20251119_224119.png"
    if os.path.exists(test_image):
        print(f"测试图片: {test_image}")
        result = tester.recognize_image(test_image)
        print(f"识别结果: {result['recognized_text']}")
        print(f"处理时间: {result['processing_time']}秒")
        print(f"PSM模式: {result.get('psm_mode', 'N/A')}")
    else:
        print(f"测试图片不存在: {test_image}")
        
        # 测试多个PSM模式
        print("\n测试多个PSM模式...")
        psm_results = tester.test_multiple_psm(test_image)
        for psm_key, psm_result in psm_results.items():
            print(f"{psm_key}: {psm_result['recognized_text']}")


if __name__ == "__main__":
    main()

