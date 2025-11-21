"""
OCR验证码对比测试主脚本
读取test_config.json配置文件，使用PaddleOCR、EasyOCR和Tesseract进行对比测试
自动计算准确率并生成对比报告
"""
import json
import os
import csv
import time
import numpy as np
from typing import List, Dict, Any
from datetime import datetime

from paddleocr_test import PaddleOCRTest
from easyocr_test import EasyOCRTest
from tesseract_test import TesseractOCRTest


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


class OCRComparison:
    def __init__(self, config_file='test_config.json'):
        """
        初始化OCR对比测试对象
        
        Args:
            config_file: 配置文件路径
        """
        self.config_file = config_file
        self.test_cases = []
        self.results = []
        self.load_config()
        
        # 初始化三个OCR测试对象
        print("初始化OCR测试对象...")
        self.paddleocr_tester = PaddleOCRTest(lang='en', text_det_thresh=0.2, text_det_box_thresh=0.4)
        self.easyocr_tester = EasyOCRTest(languages=['en'], gpu=False)
        self.tesseract_tester = TesseractOCRTest(lang='eng', psm=7, oem=3)
        print("OCR测试对象初始化完成\n")
    
    def load_config(self):
        """加载配置文件"""
        if not os.path.exists(self.config_file):
            raise FileNotFoundError(f"配置文件不存在: {self.config_file}")
        
        with open(self.config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        self.test_cases = config.get('test_cases', [])
        
        if not self.test_cases:
            raise ValueError("配置文件中没有测试用例")
        
        print(f"已加载 {len(self.test_cases)} 个测试用例\n")
    
    def check_accuracy(self, recognized_text: str, expected_captcha: str) -> Dict:
        """
        检查识别准确率
        只要识别文本中包含期望的验证码，就认为完全正确
        
        Args:
            recognized_text: 识别出的文本
            expected_captcha: 期望的验证码
            
        Returns:
            包含准确率信息的字典
        """
        if not expected_captcha:
            return {
                "is_correct": None,
                "accuracy": None,
                "match_type": "no_expected_value"
            }
        
        # 去除空格和特殊字符，只保留数字和字母
        recognized_clean = ''.join(c for c in recognized_text if c.isalnum())
        expected_clean = ''.join(c for c in expected_captcha if c.isalnum())
        
        # 检查识别文本中是否包含期望的验证码（完全匹配）
        # 只要包含验证码就认为完全正确
        is_correct = expected_clean.lower() in recognized_clean.lower()
        
        # 计算字符匹配率
        if expected_clean:
            matched_chars = sum(1 for c in expected_clean.lower() if c in recognized_clean.lower())
            accuracy = matched_chars / len(expected_clean)
        else:
            accuracy = 0.0
        
        # 如果完全匹配，准确率设为1.0
        if is_correct:
            accuracy = 1.0
        
        match_type = "exact" if is_correct else ("partial" if accuracy > 0 else "none")
        
        return {
            "is_correct": is_correct,
            "accuracy": round(accuracy, 4),
            "match_type": match_type
        }
    
    def run_comparison(self):
        """运行对比测试"""
        print("=" * 80)
        print("开始OCR对比测试")
        print("=" * 80)
        print()
        
        total_cases = len(self.test_cases)
        
        for idx, test_case in enumerate(self.test_cases, 1):
            image_path = test_case.get('image_path')
            expected_captcha = test_case.get('expected_captcha', '')
            description = test_case.get('description', '')
            
            print(f"[{idx}/{total_cases}] {description or image_path}")
            print(f"图片: {image_path}")
            print(f"期望验证码: {expected_captcha if expected_captcha else '(未提供)'}")
            print("-" * 80)
            
            # 检查图片是否存在
            if not os.path.exists(image_path):
                print(f"警告: 图片文件不存在: {image_path}\n")
                continue
            
            case_result = {
                "image_path": image_path,
                "expected_captcha": expected_captcha,
                "description": description,
                "paddleocr": {},
                "easyocr": {},
                "tesseract": {}
            }
            
            # 测试PaddleOCR
            print("测试 PaddleOCR...")
            try:
                paddle_result = self.paddleocr_tester.recognize_image(image_path)
                accuracy_info = self.check_accuracy(paddle_result.get('recognized_text', ''), expected_captcha)
                case_result["paddleocr"] = {
                    **paddle_result,
                    **accuracy_info
                }
                print(f"  结果: {paddle_result.get('recognized_text', '')}")
                print(f"  准确率: {accuracy_info.get('accuracy', 'N/A')}")
                print(f"  时间: {paddle_result.get('processing_time', 0)}秒")
            except Exception as e:
                print(f"  错误: {e}")
                case_result["paddleocr"] = {"error": str(e)}
            
            # 测试EasyOCR
            print("测试 EasyOCR...")
            try:
                easy_result = self.easyocr_tester.recognize_image(image_path)
                accuracy_info = self.check_accuracy(easy_result.get('recognized_text', ''), expected_captcha)
                case_result["easyocr"] = {
                    **easy_result,
                    **accuracy_info
                }
                print(f"  结果: {easy_result.get('recognized_text', '')}")
                print(f"  准确率: {accuracy_info.get('accuracy', 'N/A')}")
                print(f"  时间: {easy_result.get('processing_time', 0)}秒")
            except Exception as e:
                print(f"  错误: {e}")
                case_result["easyocr"] = {"error": str(e)}
            
            # 测试Tesseract
            print("测试 Tesseract...")
            try:
                tesseract_result = self.tesseract_tester.recognize_image(image_path)
                accuracy_info = self.check_accuracy(tesseract_result.get('recognized_text', ''), expected_captcha)
                case_result["tesseract"] = {
                    **tesseract_result,
                    **accuracy_info
                }
                print(f"  结果: {tesseract_result.get('recognized_text', '')}")
                print(f"  准确率: {accuracy_info.get('accuracy', 'N/A')}")
                print(f"  时间: {tesseract_result.get('processing_time', 0)}秒")
            except Exception as e:
                print(f"  错误: {e}")
                case_result["tesseract"] = {"error": str(e)}
            
            self.results.append(case_result)
            print()
        
        print("=" * 80)
        print("对比测试完成")
        print("=" * 80)
    
    def generate_summary(self) -> Dict:
        """生成统计摘要"""
        total = len(self.results)
        
        summary = {
            "total_images": total,
            "paddleocr": {
                "correct_count": 0,
                "partial_count": 0,
                "total_time": 0.0,
                "results": []
            },
            "easyocr": {
                "correct_count": 0,
                "partial_count": 0,
                "total_time": 0.0,
                "results": []
            },
            "tesseract": {
                "correct_count": 0,
                "partial_count": 0,
                "total_time": 0.0,
                "results": []
            }
        }
        
        for result in self.results:
            for lib_name in ['paddleocr', 'easyocr', 'tesseract']:
                lib_result = result.get(lib_name, {})
                
                if 'error' in lib_result:
                    continue
                
                is_correct = lib_result.get('is_correct')
                match_type = lib_result.get('match_type')
                processing_time = lib_result.get('processing_time', 0)
                
                summary[lib_name]["total_time"] += processing_time
                summary[lib_name]["results"].append({
                    "image": result["image_path"],
                    "expected": result["expected_captcha"],
                    "recognized": lib_result.get('recognized_text', ''),
                    "is_correct": is_correct,
                    "match_type": match_type,
                    "accuracy": lib_result.get('accuracy'),
                    "time": processing_time
                })
                
                if is_correct:
                    summary[lib_name]["correct_count"] += 1
                elif match_type == "partial":
                    summary[lib_name]["partial_count"] += 1
        
        # 计算准确率和平均时间
        for lib_name in ['paddleocr', 'easyocr', 'tesseract']:
            lib_summary = summary[lib_name]
            valid_count = len([r for r in lib_summary["results"] if r["is_correct"] is not None])
            
            if valid_count > 0:
                lib_summary["accuracy"] = round(lib_summary["correct_count"] / valid_count, 4)
                lib_summary["avg_time"] = round(lib_summary["total_time"] / valid_count, 4)
            else:
                lib_summary["accuracy"] = 0.0
                lib_summary["avg_time"] = 0.0
        
        return summary
    
    def save_results(self, output_dir='comparison_results'):
        """保存对比结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存详细结果JSON
        json_file = os.path.join(output_dir, f'comparison_results_{timestamp}.json')
        
        # 转换numpy类型为Python原生类型
        results_to_save = convert_numpy_types({
            "test_config": self.config_file,
            "test_time": timestamp,
            "results": self.results,
            "summary": self.generate_summary()
        })
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(results_to_save, f, ensure_ascii=False, indent=2)
        
        print(f"详细结果已保存到: {json_file}")
        
        # 保存CSV对比报告
        csv_file = os.path.join(output_dir, f'comparison_report_{timestamp}.csv')
        with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            
            # 表头
            writer.writerow([
                '图片名称', '期望验证码', '描述',
                'PaddleOCR结果', 'PaddleOCR准确率', 'PaddleOCR时间(秒)',
                'EasyOCR结果', 'EasyOCR准确率', 'EasyOCR时间(秒)',
                'Tesseract结果', 'Tesseract准确率', 'Tesseract时间(秒)'
            ])
            
            # 数据行
            for result in self.results:
                image_name = os.path.basename(result['image_path'])
                expected = result.get('expected_captcha', '')
                description = result.get('description', '')
                
                # PaddleOCR
                paddle = result.get('paddleocr', {})
                paddle_text = paddle.get('recognized_text', '')
                paddle_acc = paddle.get('accuracy', '')
                paddle_time = paddle.get('processing_time', '')
                
                # EasyOCR
                easy = result.get('easyocr', {})
                easy_text = easy.get('recognized_text', '')
                easy_acc = easy.get('accuracy', '')
                easy_time = easy.get('processing_time', '')
                
                # Tesseract
                tesseract = result.get('tesseract', {})
                tesseract_text = tesseract.get('recognized_text', '')
                tesseract_acc = tesseract.get('accuracy', '')
                tesseract_time = tesseract.get('processing_time', '')
                
                writer.writerow([
                    image_name, expected, description,
                    paddle_text, paddle_acc, paddle_time,
                    easy_text, easy_acc, easy_time,
                    tesseract_text, tesseract_acc, tesseract_time
                ])
        
        print(f"CSV报告已保存到: {csv_file}")
        
        # 打印统计摘要
        summary = self.generate_summary()
        print("\n" + "=" * 80)
        print("统计摘要")
        print("=" * 80)
        print(f"总测试图片数: {summary['total_images']}")
        print()
        
        for lib_name in ['paddleocr', 'easyocr', 'tesseract']:
            lib_summary = summary[lib_name]
            print(f"{lib_name.upper()}:")
            print(f"  完全正确: {lib_summary['correct_count']}")
            print(f"  部分匹配: {lib_summary['partial_count']}")
            print(f"  准确率: {lib_summary.get('accuracy', 0):.2%}")
            print(f"  平均处理时间: {lib_summary.get('avg_time', 0):.4f}秒")
            print()


def main():
    """主函数"""
    try:
        # 创建对比测试对象
        comparison = OCRComparison(config_file='test_config.json')
        
        # 运行对比测试
        comparison.run_comparison()
        
        # 保存结果
        comparison.save_results()
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

