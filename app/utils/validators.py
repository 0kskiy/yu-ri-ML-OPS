import re
import json
from typing import Dict, List, Any, Optional, Tuple, Union
from datetime import datetime
import logging
from urllib.parse import urlparse
import hashlib

logger = logging.getLogger(__name__)

class ValidatorError(Exception):
    """Базовое исключение для ошибок валидации"""
    def __init__(self, message: str, field: str = None, code: str = None):
        self.message = message
        self.field = field
        self.code = code or "VALIDATION_ERROR"
        super().__init__(self.message)

class TextValidator:
    """Валидатор текстовых данных"""
    
    @staticmethod
    def validate_length(text: str, min_len: int = 1, max_len: int = None, 
                       field_name: str = "текст") -> Tuple[bool, Optional[str]]:
        """
        Проверка длины текста
        
        Args:
            text: Проверяемый текст
            min_len: Минимальная длина
            max_len: Максимальная длина
            field_name: Имя поля для сообщения об ошибке
            
        Returns:
            Кортеж (успех, сообщение_об_ошибке)
        """
        if not isinstance(text, str):
            return False, f"{field_name} должен быть строкой"
        
        text_len = len(text.strip())
        
        if text_len < min_len:
            return False, f"{field_name} слишком короткий. Минимум {min_len} символов"
        
        if max_len and text_len > max_len:
            return False, f"{field_name} слишком длинный. Максимум {max_len} символов"
        
        return True, None
    
    @staticmethod
    def validate_not_empty(text: str, field_name: str = "текст") -> Tuple[bool, Optional[str]]:
        """Проверка, что текст не пустой"""
        if not text or not text.strip():
            return False, f"{field_name} не может быть пустым"
        return True, None
    
    @staticmethod
    def validate_contract_text(text: str) -> Tuple[bool, Optional[str]]:
        """
        Специальная валидация текста договора
        
        Args:
            text: Текст договора
            
        Returns:
            Кортеж (успех, сообщение_об_ошибке)
        """
        # Проверка длины
        if len(text) < 50:
            return False, "Текст договора слишком короткий. Минимум 50 символов"
        
        if len(text) > 100000:
            return False, "Текст договора слишком длинный. Максимум 100000 символов"
        
        # Проверка на наличие ключевых слов договора
        contract_keywords = [
            'договор', 'соглашение', 'контракт', 'сторона', 'стороны',
            'обязательство', 'обязательства', 'условия', 'пункт',
            'статья', 'подпись', 'дата', 'реквизиты'
        ]
        
        text_lower = text.lower()
        found_keywords = [kw for kw in contract_keywords if kw in text_lower]
        
        if len(found_keywords) < 3:
            return False, "Текст не похож на договор. Не найдено достаточно ключевых слов"
        
        # Проверка на минимальную структурированность
        # Договор должен содержать хотя бы некоторые разделители
        if text_lower.count('\n') < 2 and text_lower.count(';') < 3:
            return False, "Текст недостаточно структурирован. Возможно, это не полный договор"
        
        # Проверка на мусор (только спецсимволы или цифры)
        clean_text = re.sub(r'\s+', '', text)
        if len(clean_text) < len(text) * 0.3:  # Если больше 70% пробелов/переносов
            return False, "Текст содержит слишком много пробелов или пустых строк"
        
        # Проверка на валидность кодировки (базовая)
        try:
            text.encode('utf-8').decode('utf-8')
        except UnicodeDecodeError:
            return False, "Некорректная кодировка текста. Используйте UTF-8"
        
        return True, None
    
    @staticmethod
    def validate_json_text(text: str) -> Tuple[bool, Optional[str]]:
        """Проверка, является ли текст валидным JSON"""
        try:
            json.loads(text)
            return True, None
        except json.JSONDecodeError as e:
            return False, f"Некорректный JSON: {str(e)}"
    
    @staticmethod
    def validate_no_html(text: str, field_name: str = "текст") -> Tuple[bool, Optional[str]]:
        """Проверка на отсутствие HTML тегов"""
        html_pattern = re.compile(r'<[^>]+>')
        if html_pattern.search(text):
            return False, f"{field_name} не должен содержать HTML тегов"
        return True, None
    
    @staticmethod
    def validate_no_special_chars_excessive(text: str, threshold: float = 0.3) -> Tuple[bool, Optional[str]]:
        """Проверка на чрезмерное количество специальных символов"""
        if not text:
            return True, None
        
        special_chars = re.findall(r'[^\w\sа-яА-Яa-zA-Z0-9.,!?-]', text)
        special_ratio = len(special_chars) / len(text) if text else 0
        
        if special_ratio > threshold:
            return False, "Текст содержит слишком много специальных символов"
        
        return True, None
    
    @staticmethod
    def validate_language(text: str, expected_language: str = 'ru') -> Tuple[bool, Optional[str]]:
        """
        Базовая проверка языка текста
        
        Args:
            text: Проверяемый текст
            expected_language: Ожидаемый язык ('ru', 'en', 'kz')
            
        Returns:
            Кортеж (успех, сообщение_об_ошибке)
        """
        if not text:
            return True, None
        
        # Простая проверка по частоте букв
        ru_letters = re.findall(r'[а-яА-Я]', text)
        en_letters = re.findall(r'[a-zA-Z]', text)
        kz_letters = re.findall(r'[әғқңөұүһӘҒҚҢӨҰҮҺ]', text)
        
        ru_ratio = len(ru_letters) / len(text) if text else 0
        en_ratio = len(en_letters) / len(text) if text else 0
        kz_ratio = len(kz_letters) / len(text) if text else 0
        
        if expected_language == 'ru' and ru_ratio < 0.3 and en_ratio > 0.3:
            return False, "Текст должен быть на русском языке"
        elif expected_language == 'en' and en_ratio < 0.3 and ru_ratio > 0.3:
            return False, "Текст должен быть на английском языке"
        elif expected_language == 'kz' and kz_ratio < 0.1 and ru_ratio > 0.3:
            return False, "Текст должен быть на казахском языке"
        
        return True, None

class NumberValidator:
    """Валидатор числовых данных"""
    
    @staticmethod
    def validate_integer(value: Any, min_val: int = None, max_val: int = None,
                        field_name: str = "число") -> Tuple[bool, Optional[str]]:
        """Проверка целого числа"""
        try:
            int_val = int(value)
        except (ValueError, TypeError):
            return False, f"{field_name} должно быть целым числом"
        
        if min_val is not None and int_val < min_val:
            return False, f"{field_name} должно быть не меньше {min_val}"
        
        if max_val is not None and int_val > max_val:
            return False, f"{field_name} должно быть не больше {max_val}"
        
        return True, None
    
    @staticmethod
    def validate_float(value: Any, min_val: float = None, max_val: float = None,
                      field_name: str = "число") -> Tuple[bool, Optional[str]]:
        """Проверка дробного числа"""
        try:
            float_val = float(value)
        except (ValueError, TypeError):
            return False, f"{field_name} должно быть числом"
        
        if min_val is not None and float_val < min_val:
            return False, f"{field_name} должно быть не меньше {min_val}"
        
        if max_val is not None and float_val > max_val:
            return False, f"{field_name} должно быть не больше {max_val}"
        
        return True, None
    
    @staticmethod
    def validate_percentage(value: Any, field_name: str = "процент") -> Tuple[bool, Optional[str]]:
        """Проверка процентного значения (0-100)"""
        return NumberValidator.validate_float(value, 0.0, 100.0, field_name)
    
    @staticmethod
    def validate_positive(value: Any, field_name: str = "число") -> Tuple[bool, Optional[str]]:
        """Проверка положительного числа"""
        return NumberValidator.validate_float(value, 0.0, None, field_name)

class DateValidator:
    """Валидатор дат и времени"""
    
    @staticmethod
    def validate_date_format(date_str: str, format: str = "%Y-%m-%d", 
                           field_name: str = "дата") -> Tuple[bool, Optional[str]]:
        """Проверка формата даты"""
        try:
            datetime.strptime(date_str, format)
            return True, None
        except ValueError:
            return False, f"{field_name} должна быть в формате {format}"
    
    @staticmethod
    def validate_date_range(date_str: str, min_date: str = None, max_date: str = None,
                          format: str = "%Y-%m-%d", field_name: str = "дата") -> Tuple[bool, Optional[str]]:
        """Проверка даты в диапазоне"""
        try:
            date = datetime.strptime(date_str, format)
        except ValueError:
            return False, f"{field_name} должна быть в формате {format}"
        
        if min_date:
            min_date_obj = datetime.strptime(min_date, format)
            if date < min_date_obj:
                return False, f"{field_name} должна быть не раньше {min_date}"
        
        if max_date:
            max_date_obj = datetime.strptime(max_date, format)
            if date > max_date_obj:
                return False, f"{field_name} должна быть не позже {max_date}"
        
        return True, None
    
    @staticmethod
    def validate_timestamp(timestamp: Any, field_name: str = "временная_метка") -> Tuple[bool, Optional[str]]:
        """Проверка валидности timestamp"""
        try:
            ts = float(timestamp)
            # Проверяем разумные границы (с 2000 по 2100 год)
            if ts < 946684800 or ts > 4102444800:  # 2000-01-01 - 2100-01-01
                return False, f"{field_name} вне допустимого диапазона"
            return True, None
        except (ValueError, TypeError):
            return False, f"{field_name} должна быть числовым timestamp"

class FileValidator:
    """Валидатор файлов и путей"""
    
    @staticmethod
    def validate_file_path(path: str, check_exists: bool = True,
                          allowed_extensions: List[str] = None) -> Tuple[bool, Optional[str]]:
        """Проверка пути к файлу"""
        if not path or not isinstance(path, str):
            return False, "Путь к файлу должен быть строкой"
        
        # Проверка на запрещенные символы
        forbidden_chars = ['..', '~', '|', '&', ';', '$', '`']
        for char in forbidden_chars:
            if char in path:
                return False, f"Путь содержит запрещенные символы: {char}"
        
        # Проверка расширения
        if allowed_extensions:
            ext = path.split('.')[-1].lower() if '.' in path else ''
            if ext not in allowed_extensions:
                return False, f"Недопустимое расширение файла. Допустимые: {', '.join(allowed_extensions)}"
        
        # Проверка существования
        if check_exists:
            try:
                import os
                if not os.path.exists(path):
                    return False, f"Файл не существует: {path}"
            except Exception:
                return False, "Ошибка при проверке существования файла"
        
        return True, None
    
    @staticmethod
    def validate_file_size(file_path: str, max_size_mb: float = 10.0) -> Tuple[bool, Optional[str]]:
        """Проверка размера файла"""
        try:
            import os
            size_bytes = os.path.getsize(file_path)
            size_mb = size_bytes / (1024 * 1024)
            
            if size_mb > max_size_mb:
                return False, f"Файл слишком большой. Максимум: {max_size_mb} MB"
            
            return True, None
        except Exception as e:
            return False, f"Ошибка при проверке размера файла: {str(e)}"
    
    @staticmethod
    def validate_jsonl_file(file_path: str, max_lines: int = 100000) -> Tuple[bool, Optional[str]]:
        """Проверка JSONL файла"""
        # Проверка существования
        exists, msg = FileValidator.validate_file_path(file_path, check_exists=True)
        if not exists:
            return False, msg
        
        # Проверка размера
        size_ok, msg = FileValidator.validate_file_size(file_path, max_size_mb=100.0)
        if not size_ok:
            return False, msg
        
        # Проверка формата JSONL
        try:
            import json
            line_count = 0
            
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line_count += 1
                    if line_count > max_lines:
                        return False, f"Файл содержит слишком много строк. Максимум: {max_lines}"
                    
                    line = line.strip()
                    if line:  # Пропускаем пустые строки
                        try:
                            json.loads(line)
                        except json.JSONDecodeError as e:
                            return False, f"Ошибка в строке {line_count}: {str(e)}"
            
            if line_count == 0:
                return False, "Файл пустой"
            
            return True, None
            
        except Exception as e:
            return False, f"Ошибка при чтении файла: {str(e)}"

class NetworkValidator:
    """Валидатор сетевых данных"""
    
    @staticmethod
    def validate_url(url: str, allowed_domains: List[str] = None,
                    require_https: bool = False) -> Tuple[bool, Optional[str]]:
        """Проверка URL"""
        if not url:
            return False, "URL не может быть пустым"
        
        try:
            result = urlparse(url)
            
            # Проверка схемы
            if not result.scheme:
                return False, "URL должен содержать схему (http:// или https://)"
            
            if require_https and result.scheme != 'https':
                return False, "Требуется HTTPS протокол"
            
            # Проверка домена
            if not result.netloc:
                return False, "URL должен содержать домен"
            
            # Проверка разрешенных доменов
            if allowed_domains:
                domain_match = False
                for allowed in allowed_domains:
                    if result.netloc.endswith(allowed):
                        domain_match = True
                        break
                
                if not domain_match:
                    return False, f"Домен не разрешен. Разрешены: {', '.join(allowed_domains)}"
            
            return True, None
            
        except Exception as e:
            return False, f"Некорректный URL: {str(e)}"
    
    @staticmethod
    def validate_ip_address(ip: str) -> Tuple[bool, Optional[str]]:
        """Проверка IP адреса"""
        ipv4_pattern = r'^(\d{1,3}\.){3}\d{1,3}$'
        ipv6_pattern = r'^([0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}$'
        
        import re
        if re.match(ipv4_pattern, ip):
            # Проверка диапазонов IPv4
            parts = ip.split('.')
            for part in parts:
                if not 0 <= int(part) <= 255:
                    return False, "Некорректный IPv4 адрес"
            return True, None
        elif re.match(ipv6_pattern, ip):
            return True, None
        else:
            return False, "Некорректный IP адрес"
    
    @staticmethod
    def validate_email(email: str) -> Tuple[bool, Optional[str]]:
        """Базовая проверка email"""
        email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        
        import re
        if not re.match(email_pattern, email):
            return False, "Некорректный email адрес"
        
        return True, None

class BusinessValidator:
    """Валидатор бизнес-логики"""
    
    @staticmethod
    def validate_contract_data(data: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Валидация данных договора"""
        required_fields = ['title', 'parties', 'date', 'content']
        
        for field in required_fields:
            if field not in data:
                return False, f"Отсутствует обязательное поле: {field}"
        
        # Проверка заголовка
        title_ok, msg = TextValidator.validate_length(data['title'], 5, 200, 'название договора')
        if not title_ok:
            return False, msg
        
        # Проверка сторон
        if not isinstance(data['parties'], list) or len(data['parties']) < 2:
            return False, "Договор должен содержать минимум две стороны"
        
        for party in data['parties']:
            if not isinstance(party, dict) or 'name' not in party:
                return False, "Каждая сторона должна иметь имя"
        
        # Проверка даты
        date_ok, msg = DateValidator.validate_date_format(data.get('date'), "%Y-%m-%d", "дата договора")
        if not date_ok:
            return False, msg
        
        # Проверка содержания
        content_ok, msg = TextValidator.validate_contract_text(data['content'])
        if not content_ok:
            return False, msg
        
        return True, None
    
    @staticmethod
    def validate_analysis_request(data: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Валидация запроса на анализ"""
        # Проверка наличия промпта
        if 'prompt' not in data:
            return False, "Отсутствует поле 'prompt'"
        
        # Проверка текста договора
        prompt_ok, msg = TextValidator.validate_contract_text(data['prompt'])
        if not prompt_ok:
            return False, msg
        
        # Проверка max_tokens
        if 'max_tokens' in data:
            tokens_ok, msg = NumberValidator.validate_integer(
                data['max_tokens'], 1, 8000, 'max_tokens'
            )
            if not tokens_ok:
                return False, msg
        
        # Проверка temperature
        if 'temperature' in data:
            temp_ok, msg = NumberValidator.validate_float(
                data['temperature'], 0.0, 2.0, 'temperature'
            )
            if not temp_ok:
                return False, msg
        
        # Проверка языка
        if 'language' in data:
            if data['language'] not in ['ru', 'en', 'kz']:
                return False, "Неподдерживаемый язык. Доступные: ru, en, kz"
        
        return True, None
    
    @staticmethod
    def validate_batch_request(data: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Валидация пакетного запроса"""
        # Проверка наличия списка промптов
        if 'prompts' not in data or not isinstance(data['prompts'], list):
            return False, "Отсутствует или некорректен список промптов"
        
        if len(data['prompts']) == 0:
            return False, "Список промптов не может быть пустым"
        
        if len(data['prompts']) > 10:
            return False, "Слишком много промптов. Максимум: 10"
        
        # Проверка каждого промпта
        for i, prompt in enumerate(data['prompts']):
            prompt_ok, msg = TextValidator.validate_contract_text(prompt)
            if not prompt_ok:
                return False, f"Промпт #{i+1}: {msg}"
        
        # Проверка дополнительных параметров
        if 'max_tokens' in data:
            tokens_ok, msg = NumberValidator.validate_integer(
                data['max_tokens'], 1, 8000, 'max_tokens'
            )
            if not tokens_ok:
                return False, msg
        
        if 'temperature' in data:
            temp_ok, msg = NumberValidator.validate_float(
                data['temperature'], 0.0, 2.0, 'temperature'
            )
            if not temp_ok:
                return False, msg
        
        return True, None
    
    @staticmethod
    def validate_search_request(data: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Валидация поискового запроса"""
        if 'query' not in data:
            return False, "Отсутствует поле 'query'"
        
        # Проверка запроса
        query_ok, msg = TextValidator.validate_length(data['query'], 3, 500, 'поисковый запрос')
        if not query_ok:
            return False, msg
        
        # Проверка коллекции
        if 'collection' not in data:
            return False, "Отсутствует поле 'collection'"
        
        if data['collection'] not in ['examples', 'laws', 'both']:
            return False, "Некорректная коллекция. Доступные: examples, laws, both"
        
        # Проверка лимита
        if 'limit' in data:
            limit_ok, msg = NumberValidator.validate_integer(data['limit'], 1, 50, 'limit')
            if not limit_ok:
                return False, msg
        
        return True, None

class SecurityValidator:
    """Валидатор безопасности"""
    
    @staticmethod
    def validate_no_sql_injection(text: str) -> Tuple[bool, Optional[str]]:
        """Базовая проверка на SQL инъекции"""
        sql_keywords = [
            'SELECT', 'INSERT', 'UPDATE', 'DELETE', 'DROP', 'UNION',
            'OR', 'AND', 'WHERE', 'FROM', 'TABLE', 'DATABASE'
        ]
        
        text_upper = text.upper()
        for keyword in sql_keywords:
            # Проверяем ключевые слова с пробелами или скобками вокруг
            patterns = [
                f' {keyword} ',
                f'{keyword}(',
                f'){keyword}',
                f';{keyword}'
            ]
            
            for pattern in patterns:
                if pattern in text_upper:
                    return False, f"Обнаружено подозрительное ключевое слово: {keyword}"
        
        return True, None
    
    @staticmethod
    def validate_no_xss(text: str) -> Tuple[bool, Optional[str]]:
        """Проверка на XSS атаки"""
        xss_patterns = [
            r'<script.*?>.*?</script>',
            r'javascript:',
            r'onload=',
            r'onerror=',
            r'onclick=',
            r'eval\(.*\)',
            r'alert\(.*\)'
        ]
        
        import re
        for pattern in xss_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return False, "Обнаружена потенциальная XSS атака"
        
        return True, None
    
    @staticmethod
    def validate_api_key(api_key: str, min_length: int = 20) -> Tuple[bool, Optional[str]]:
        """Базовая проверка API ключа"""
        if not api_key or not isinstance(api_key, str):
            return False, "API ключ должен быть строкой"
        
        if len(api_key) < min_length:
            return False, f"API ключ слишком короткий. Минимум {min_length} символов"
        
        # Проверка на простые ключи
        common_patterns = [
            r'^sk_test_.*$',
            r'^sk_live_.*$',
            r'^[0-9a-f]{32}$',  # MD5 хэш
            r'^[A-Z0-9]{20}$'   # Простой ключ из заглавных букв и цифр
        ]
        
        import re
        for pattern in common_patterns:
            if re.match(pattern, api_key):
                # Это может быть валидный ключ, но проверяем на слишком простые
                if api_key == 'sk_test_' + '0' * 20 or api_key == '0' * 32:
                    return False, "API ключ слишком простой"
        
        return True, None
    
    @staticmethod
    def sanitize_input(text: str) -> str:
        """Очистка ввода от потенциально опасных символов"""
        if not text:
            return ""
        
        # Удаляем нулевые байты
        text = text.replace('\0', '')
        
        # Экранируем HTML
        import html
        text = html.escape(text)
        
        # Удаляем лишние пробелы
        text = ' '.join(text.split())
        
        return text.strip()

class ConfigurationValidator:
    """Валидатор конфигурационных данных"""
    
    @staticmethod
    def validate_model_path(path: str) -> Tuple[bool, Optional[str]]:
        """Проверка пути к модели"""
        # Проверка базовых условий
        if not path:
            return False, "Путь к модели не может быть пустым"
        
        # Проверка на существование (если путь абсолютный)
        if path.startswith('/'):
            import os
            if not os.path.exists(path):
                return False, f"Путь к модели не существует: {path}"
            
            # Проверка на наличие файлов модели
            model_files = ['config.json', 'pytorch_model.bin', 'model.safetensors']
            has_model_files = any(os.path.exists(os.path.join(path, f)) for f in model_files)
            
            if not has_model_files:
                return False, f"В указанной директории нет файлов модели: {path}"
        
        return True, None
    
    @staticmethod
    def validate_database_config(config: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Проверка конфигурации базы данных"""
        required_fields = ['path', 'collections']
        
        for field in required_fields:
            if field not in config:
                return False, f"Отсутствует обязательное поле: {field}"
        
        # Проверка пути
        path_ok, msg = FileValidator.validate_file_path(config['path'], check_exists=False)
        if not path_ok:
            return False, f"Некорректный путь к БД: {msg}"
        
        # Проверка коллекций
        if not isinstance(config['collections'], list):
            return False, "Поле 'collections' должно быть списком"
        
        if len(config['collections']) == 0:
            return False, "Список коллекций не может быть пустым"
        
        for collection in config['collections']:
            if not isinstance(collection, str):
                return False, "Каждая коллекция должна быть строкой"
            
            if not collection.strip():
                return False, "Имя коллекции не может быть пустым"
        
        return True, None
    
    @staticmethod
    def validate_llm_config(config: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Проверка конфигурации LLM"""
        if 'api_key' not in config:
            return False, "Отсутствует API ключ"
        
        # Проверка API ключа
        key_ok, msg = SecurityValidator.validate_api_key(config['api_key'])
        if not key_ok:
            return False, f"Некорректный API ключ: {msg}"
        
        # Проверка базового URL
        if 'base_url' in config:
            url_ok, msg = NetworkValidator.validate_url(config['base_url'])
            if not url_ok:
                return False, f"Некорректный базовый URL: {msg}"
        
        # Проверка таймаутов
        if 'timeout' in config:
            timeout_ok, msg = NumberValidator.validate_positive(config['timeout'], 'timeout')
            if not timeout_ok:
                return False, msg
        
        return True, None

# Утилитарные функции для удобства
def validate_all(rules: List[Tuple[callable, List, Dict]]) -> Tuple[bool, List[str]]:
    """
    Выполнение нескольких проверок
    
    Args:
        rules: Список правил в формате (функция_валидации, args, kwargs)
    
    Returns:
        Кортеж (успех, список_ошибок)
    """
    errors = []
    
    for validator_func, args, kwargs in rules:
        success, error_msg = validator_func(*args, **kwargs)
        if not success:
            errors.append(error_msg)
    
    return len(errors) == 0, errors

def validate_with_exception(validator_func: callable, *args, **kwargs):
    """
    Выполнение валидации с выбрасыванием исключения при ошибке
    
    Args:
        validator_func: Функция валидации
        *args: Аргументы для функции
        **kwargs: Ключевые аргументы для функции
        
    Raises:
        ValidatorError: При ошибке валидации
    """
    success, error_msg = validator_func(*args, **kwargs)
    if not success:
        raise ValidatorError(error_msg)

# Декораторы для валидации
def validate_input(validator_func: callable, field_name: str = None):
    """
    Декоратор для валидации ввода функции
    
    Args:
        validator_func: Функция валидации
        field_name: Имя поля для проверки (если None, проверяется первый аргумент)
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            # Определяем, что проверять
            if field_name and field_name in kwargs:
                value = kwargs[field_name]
            elif args:
                value = args[0]  # Первый аргумент
            else:
                raise ValidatorError("Нет данных для валидации")
            
            # Выполняем валидацию
            success, error_msg = validator_func(value)
            if not success:
                raise ValidatorError(error_msg, field=field_name)
            
            # Выполняем оригинальную функцию
            return func(*args, **kwargs)
        
        return wrapper
    return decorator

# Экспортируем основные валидаторы для удобства
validate_text = TextValidator.validate_length
validate_contract = TextValidator.validate_contract_text
validate_integer = NumberValidator.validate_integer
validate_float = NumberValidator.validate_float
validate_date = DateValidator.validate_date_format
validate_file = FileValidator.validate_file_path
validate_url = NetworkValidator.validate_url
validate_email = NetworkValidator.validate_email
validate_business_request = BusinessValidator.validate_analysis_request
validate_batch_request = BusinessValidator.validate_batch_request
validate_search_request = BusinessValidator.validate_search_request
validate_security = SecurityValidator.validate_no_sql_injection
sanitize = SecurityValidator.sanitize_input