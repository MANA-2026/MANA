import json
import os
import re
import xml.etree.ElementTree as ET
import logging
from datetime import datetime
from configparser import ConfigParser
from collections import defaultdict
from tqdm import tqdm
from pathlib import Path

from androguard.misc import AnalyzeAPK
ANDROGUARD_AVAILABLE = True


class AdClueLogger:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(AdClueLogger, cls).__new__(cls)
        return cls._instance

    def __init__(self, log_dir="logs", debug_level=logging.INFO):
        if hasattr(self, '_initialized') and self._initialized:
            return

        os.makedirs(log_dir, exist_ok=True)
        log_file = f"ad_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        log_path = os.path.join(log_dir, log_file)

        self.logger = logging.getLogger('AdClueAnalyzer')
        self.logger.setLevel(logging.DEBUG)

        formatter = logging.Formatter('%(asctime)s - %(levelname)s - [%(module)s:%(funcName)s:%(lineno)d] - %(message)s')

        file_handler = logging.FileHandler(log_path, encoding='utf-8')
        file_handler.setFormatter(formatter)
        file_handler.setLevel(logging.DEBUG)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        console_handler.setLevel(debug_level)

        if not self.logger.handlers:
            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)

        self.logger.info(f"Log file: {log_path}")
        self._initialized = True

    def get_logger(self):
        return self.logger

class AdClueAnalyzer:
    def __init__(self, original_apk_path, decompiled_apk_dir, config_file_path):
        self.logger = AdClueLogger().get_logger()
        self.original_apk_path = original_apk_path
        self.decompiled_dir = decompiled_apk_dir
        self.config_path = config_file_path

        self.config = self._load_config()
        self.ad_sdk_packages = self._load_list_from_config('StaticAnalysis', 'ad_sdk_packages')
        self.ad_related_keywords = self._load_list_from_config('StaticAnalysis', 'ad_related_keywords')
        self.ad_manifest_permissions = self._load_list_from_config('StaticAnalysis', 'ad_manifest_permissions')
        self.ad_manifest_components = self._load_list_from_config('StaticAnalysis', 'ad_manifest_components')
        self.ad_meta_data_keys = self._load_list_from_config('StaticAnalysis', 'ad_meta_data_keys')
        self.ad_listener_methods = self._load_list_from_config('StaticAnalysis', 'ad_listener_methods')
        
        self.apk_obj, self.dvm_objs, self.analysis_obj = None, None, None
        if ANDROGUARD_AVAILABLE and self.original_apk_path and os.path.exists(self.original_apk_path):
            try:
                self.logger.info(f"Androguard analyze: {self.original_apk_path}")
                self.apk_obj, self.dvm_objs, self.analysis_obj = AnalyzeAPK(self.original_apk_path)
                self.logger.info(f"Androguard finish: {self.apk_obj.get_package()}")
            except Exception as e:
                self.logger.error(f"Androguard fail: {e}", exc_info=True)
                self.apk_obj, self.dvm_objs, self.analysis_obj = None, None, None
        self.resource_name_to_id_map = self._get_resource_name_to_id_map()
        
        self.logger.info("AdClueAnalyzer initialized.")

    def _load_config(self):
        cfg = ConfigParser()
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Not found: {self.config_path}")
        cfg.read(self.config_path, encoding='utf-8')
        return cfg

    def _load_list_from_config(self, section, key):
        raw_value = self.config.get(section, key, fallback='')
        return [item.strip() for item in raw_value.split(',') if item.strip()]
    
    def _get_resource_name_to_id_map(self):
        name_to_id_map = {}
        if not self.apk_obj: return name_to_id_map
        try:
            app_resources = self.apk_obj.get_android_resources()
            if app_resources:
                public_resources_xml = app_resources.get_public_resources(self.apk_obj.get_package())
                if public_resources_xml:
                    root = ET.fromstring(public_resources_xml)
                    for item in root.findall('public'):
                        res_type = item.get('type')
                        res_name = item.get('name')
                        res_id_int = int(item.get('id'), 16)
                        if res_type and res_name:
                            name_to_id_map[f"{res_type}/{res_name}"] = res_id_int
        except Exception as e:
            self.logger.error(f"Error creating resource name-to-id map: {e}")
        return name_to_id_map

    def run_analysis(self):
        self.logger.info("Starting multi-dimensional ad clue analysis...")
        manifest_clues = self._analyze_manifest()
        layout_clues = self._analyze_layouts()
        code_clues = self._analyze_code()
        report = self._integrate_results(manifest_clues, layout_clues, code_clues)
        self.logger.info("Finish analysis")
        return report

    def _analyze_manifest(self):
        self.logger.info("Analyze AndroidManifest.xml...")
        clues = {
            "permissions": [],
            "components": [],
            "meta_data": []
        }
        if not self.apk_obj:
            return clues
            
        for perm in self.apk_obj.get_permissions():
            if any(p in perm for p in self.ad_manifest_permissions):
                clues["permissions"].append(perm)

        all_components = self.apk_obj.get_activities() + self.apk_obj.get_services() + self.apk_obj.get_receivers()
        for comp in all_components:
            if any(c in comp for c in self.ad_manifest_components):
                clues["components"].append(comp)

        try:
            manifest_path = os.path.join(self.decompiled_dir, 'AndroidManifest.xml')
            tree = ET.parse(manifest_path)
            root = tree.getroot()
            android_ns = '{http://schemas.android.com/apk/res/android}'

            for meta_element in root.findall('.//application/meta-data'):
                meta_name = meta_element.get(f'{android_ns}name')
                if meta_name and any(key in meta_name for key in self.ad_meta_data_keys):
                    clues["meta_data"].append(meta_name)
                    
        except Exception as e:
            self.logger.error(f"error in analyze metadata in manifest: {e}", exc_info=True)
        
        self.logger.info(f"Manifest finish: find {len(clues['permissions'])} permissions，{len(clues['components'])} components，{len(clues['meta_data'])} metadata.")
        return clues

    def _analyze_layouts(self):
        self.logger.info("Start analyzing layout...")
        layout_clues = defaultdict(list)
        res_dir = os.path.join(self.decompiled_dir, 'res')

        if not os.path.isdir(res_dir):
            self.logger.warning(f"not found: {res_dir}")
            return dict(layout_clues)

        for dir_name in os.listdir(res_dir):
            if dir_name.startswith('layout'):
                layout_variant_dir = os.path.join(res_dir, dir_name)
                if os.path.isdir(layout_variant_dir):
                    for xml_file in os.listdir(layout_variant_dir):
                        if xml_file.endswith('.xml'):
                            xml_path = os.path.join(layout_variant_dir, xml_file)
                            try:
                                tree = ET.parse(xml_path)
                                root_el = tree.getroot()
                                android_ns_uri = 'http://schemas.android.com/apk/res/android'

                                for elem in root_el.iter():
                                    view_class = elem.tag
                                    if 'class' in elem.attrib:
                                        view_class = elem.attrib['class']
                                    elif elem.tag == 'view' and f'{{{android_ns_uri}}}name' in elem.attrib:
                                        view_class = elem.get(f'{{{android_ns_uri}}}name')
                                    
                                    raw_id = elem.get(f'{{{android_ns_uri}}}id')
                                    widget_id_str = raw_id.split('/')[-1] if raw_id and '/' in raw_id else None

                                    for prefix in self.ad_sdk_packages:
                                        if view_class and view_class.startswith(prefix):
                                            
                                            layout_rel_path = os.path.relpath(xml_path, self.decompiled_dir)
                                            res_id_int = self.resource_name_to_id_map.get(f"id/{widget_id_str}")
                                        
                                            
                                            clue = {
                                                "view_class": view_class,
                                                "id_name": widget_id_str or "N/A",
                                                "id_int_hex": hex(res_id_int) if res_id_int else "N/A",
                                                "description": f"View class '{view_class}' matches an ad SDK package '{prefix}'."
                                            }
                                            
                                            if clue not in layout_clues[layout_rel_path]:
                                                layout_clues[layout_rel_path].append(clue)
                                            
                                            break 
                            except ET.ParseError as e:
                                self.logger.error(f"Error {xml_path}: {e}")
                            except Exception as e:
                                self.logger.error(f"Error happens in  {xml_path}: {e}", exc_info=True)
        
        self.logger.info(f"Layout finish: {len(layout_clues)} ad-related files.")
        return dict(layout_clues)

    def _analyze_code(self):
        self.logger.info("Androguard analyze code...")
        self.ad_listener_methods = self._load_list_from_config('StaticAnalysis', 'ad_listener_methods')
        
        code_clues = defaultdict(list)
        if not self.analysis_obj or not self.apk_obj:
            return dict(code_clues)

        registered_activities = set(self.apk_obj.get_activities())
        for class_analysis in self.analysis_obj.get_classes():
            current_class_clues = []

            for method in class_analysis.get_methods():
                try:
                    method_class_name = method.get_class_name().replace('/', '.').strip('L;')
                    method_name = method.name

                    if method_name in self.ad_listener_methods:
                        clue = f"Class '{method_class_name}' contains ad listener callback '{method_name}'"
                        current_class_clues.append(clue)

                    for _, call, _ in method.get_xref_to():
                        called_class_name = call.class_name.replace('/', '.').strip('L;')
                        if any(called_class_name.startswith(sdk_pkg) for sdk_pkg in self.ad_sdk_packages):
                            full_call_str = f"{called_class_name}->{call.name}"
                            clue = f"Class '{method_class_name}' Method '{method_name}' calls ad API: {full_call_str}"
                            current_class_clues.append(clue)
                except Exception as e:
                    continue

            if current_class_clues:
                owner_activity = None
                
                current_class_name_dotted = class_analysis.name.replace('/', '.').strip('L;')
                if current_class_name_dotted in registered_activities:
                    owner_activity = current_class_name_dotted
                else:
                    try:
                        for super_class in class_analysis.get_supers():
                            super_class_name_dotted = super_class.name.replace('/', '.').strip('L;')
                            if super_class_name_dotted in registered_activities:
                                owner_activity = super_class_name_dotted
                                break 
                    except Exception:
                        pass

                if owner_activity:
                    for clue in current_class_clues:
                        if clue not in code_clues[owner_activity]:
                            code_clues[owner_activity].append(clue)
                else:
                    self.logger.debug(
                        f"Clues found in class '{current_class_name_dotted}, but no registered Activity could be identified."
                    )


        self.logger.info(f"Bytecode analysis completed. Code-level clues found in {len(code_clues)} registered Activities.")
        return dict(code_clues)
    
    def _integrate_results(self, manifest_clues, layout_clues, code_clues):
        self.logger.info("Integrate results...")
        integrated_report = {
            "apk_info": {
                "package_name": self.apk_obj.get_package() if self.apk_obj else "Unknown",
                "main_activity": self.apk_obj.get_main_activity() if self.apk_obj else "Unknown",
            },
            "manifest_clues": manifest_clues,
            "layout_clues": layout_clues,
            "code_clues": code_clues
        }

        return integrated_report

if __name__ == '__main__':
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    APKS_DIR = PROJECT_ROOT / "res/apks"
    CONFIG_FILENAME = "ad_config.ini"
    config_path = os.path.join(PROJECT_ROOT, "res", CONFIG_FILENAME)
    logger = AdClueLogger(log_dir=os.path.join(PROJECT_ROOT, "res", "simple_logs"), debug_level=logging.INFO).get_logger()
    apk_list = os.listdir(APKS_DIR)
    STATIC_DIR = PROJECT_ROOT / "res" / "static"
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

    for apk_name in tqdm(apk_list):
        logger.info(f"APK: {apk_name}")
        apk_path = os.path.join(APKS_DIR, apk_name)
        decompiled_path = os.path.join(PROJECT_ROOT, "res", "decompiled", apk_name.replace('.apk', ''))
        report_path = os.path.join(PROJECT_ROOT, "res", "static", f"{apk_name}_ad_clues.json")

        if not os.path.exists(apk_path):
            logger.error(f"Not found: {apk_path}")
            exit(1)
        if not os.path.exists(config_path):
            logger.error(f"Not found: {config_path}")
            exit(1)

        if not os.path.isdir(decompiled_path) or not os.listdir(decompiled_path):
            try:
                os.system(f"apktool d -f {apk_path} -o {decompiled_path}")
                logger.info(f"decompile finished: {decompiled_path}")
            except Exception as e:
                logger.error(f"apktool decompile failed: {e}")
                exit(1)

        try:
            analyzer = AdClueAnalyzer(
                original_apk_path=apk_path,
                decompiled_apk_dir=decompiled_path,
                config_file_path=config_path
            )
            final_report = analyzer.run_analysis()

            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(final_report, f, indent=4, ensure_ascii=False)
            logger.info(f"report saved to: {report_path}")

        except Exception as e:
            logger.critical(f"exceptions: {e}", exc_info=True)

        logger.info(f"--- APK Finished: {apk_name} ---")