import json
import re
from typing import Dict, Any
import google.generativeai as genai
from PIL import Image
import io

from app.core.config import settings
from app.core.exceptions import LLMError

class LLMService:
    def __init__(self):
        self.provider = settings.LLM_PROVIDER.lower()
        
        if self.provider == "gemini":
            if not settings.GEMINI_API_KEY:
                raise LLMError("Gemini API key required")
            genai.configure(api_key=settings.GEMINI_API_KEY)
            self.model = genai.GenerativeModel('gemini-1.5-flash')
        else:
            raise LLMError("Only Gemini provider supported")
    
    async def extract_structured_data(self, ocr_text: str, ocr_confidence: float) -> Dict[str, Any]:
        system_prompt = self._get_system_prompt()
        user_prompt = self._get_user_prompt(ocr_text, ocr_confidence)
        
        response = await self._call_gemini(system_prompt + "\n\n" + user_prompt)
        structured_data = self._parse_response(response)
        confidence_scores = self._calculate_confidence(structured_data, ocr_confidence)
        
        return {
            "data": structured_data,
            "confidence_scores": confidence_scores
        }
    
    async def extract_from_image_directly(self, image_content: bytes) -> Dict[str, Any]:
        image = Image.open(io.BytesIO(image_content))
        prompt = self._get_vision_prompt()
        
        response = self.model.generate_content([prompt, image])
        data = self._parse_response(response.text)
        confidence = self._calculate_confidence(data, 0.9)
        
        return {
            "data": data,
            "confidence_scores": confidence
        }
    
    async def _call_gemini(self, prompt: str) -> str:
        response = self.model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.1,
                max_output_tokens=2000,
            )
        )
        return response.text
    
    def _get_system_prompt(self) -> str:
        return """Extract structured information from marksheet text. Return valid JSON only.

Confidence scoring (0.0-1.0):
- 0.9-1.0: Clear text
- 0.5-0.9: Readable with minor issues  
- 0.1-0.5: Unclear or corrupted
- 0.0: Not found

Extract names, numbers, dates, grades, subjects, and marks accurately."""

    def _get_user_prompt(self, ocr_text: str, ocr_confidence: float) -> str:
        return f"""Text: {ocr_text}

Return JSON:
{{
    "candidate_details": {{"name": null, "roll_number": null, "confidence": 0.0}},
    "subjects": [{{"subject_name": "", "obtained_marks": null, "confidence": 0.0}}],
    "overall_result": {{"result": null, "percentage": null, "confidence": 0.0}},
    "issue_details": {{"issue_date": null, "confidence": 0.0}},
    "additional_fields": {{}}
}}"""
    
    def _get_vision_prompt(self) -> str:
        return """Extract data from this marksheet image. Return only JSON:

{
    "candidate_details": {"name": null, "roll_number": null, "confidence": 0.0},
    "subjects": [{"subject_name": "", "obtained_marks": null, "confidence": 0.0}],
    "overall_result": {"result": null, "percentage": null, "confidence": 0.0},
    "issue_details": {"issue_date": null, "confidence": 0.0},
    "additional_fields": {}
}"""

    def _parse_response(self, response: str) -> Dict[str, Any]:
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        json_str = json_match.group(0) if json_match else response
        
        data = json.loads(json_str)
        self._fix_structure(data)
        return data
    
    def _fix_structure(self, data: Dict[str, Any]) -> None:
        defaults = {
            'candidate_details': {'name': None, 'roll_number': None, 'confidence': 0.0},
            'subjects': [],
            'overall_result': {'result': None, 'confidence': 0.0},
            'issue_details': {'issue_date': None, 'confidence': 0.0}
        }
        
        for key, default in defaults.items():
            if key not in data:
                data[key] = default
    
    def _calculate_confidence(self, data: Dict[str, Any], base_confidence: float) -> Dict[str, float]:
        candidate_conf = data.get('candidate_details', {}).get('confidence', 0.0)
        
        subjects = data.get('subjects', [])
        subjects_conf = sum(s.get('confidence', 0.0) for s in subjects) / len(subjects) if subjects else 0.0
        
        result_conf = data.get('overall_result', {}).get('confidence', 0.0)
        
        overall = (candidate_conf * 0.3 + subjects_conf * 0.5 + result_conf * 0.2 + base_confidence) / 2
        
        return {
            "overall_confidence": round(overall, 2),
            "candidate_details_confidence": round(candidate_conf, 2),
            "subjects_confidence": round(subjects_conf, 2),
            "overall_result_confidence": round(result_conf, 2),
            "ocr_quality_score": round(base_confidence, 2)
        }