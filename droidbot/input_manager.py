import json
import logging
import subprocess
import time
import os

from .input_event import EventLog
from .input_policy import UtgBasedInputPolicy, UtgNaiveSearchPolicy, UtgGreedySearchPolicy, \
                        UtgReplayPolicy, \
                        ManualPolicy, \
                        POLICY_NAIVE_DFS, POLICY_GREEDY_DFS, \
                        POLICY_NAIVE_BFS , POLICY_GREEDY_BFS, \
                        POLICY_REPLAY, POLICY_MEMORY_GUIDED, POLICY_LLM_GUIDED, \
                        POLICY_MANUAL, POLICY_MONKEY, POLICY_NONE, POLICY_AD, POLICY_PRE, POLICY_ADGPE, POLICY_MAD, POLICY_VIP

DEFAULT_POLICY = POLICY_GREEDY_DFS 
DEFAULT_EVENT_INTERVAL = 5
DEFAULT_EVENT_COUNT = 200
DEFAULT_TIMEOUT = 300


class UnknownInputException(Exception):
    pass


class InputManager(object):
    """
    This class manages all events to send during app running
    """

    def __init__(self, device, app, policy_name, random_input,
                 event_count, event_interval,
                 script_path=None, profiling_method=None, master=None,
                 replay_output=None, ablation_mode=None, dataset=None):
        """
        manage input event sent to the target device
        :param device: instance of Device
        :param app: instance of App
        :param policy_name: policy of generating events, string
        :return:
        """
        self.logger = logging.getLogger('InputEventManager')
        self.enabled = True

        self.device = device
        self.app = app
        self.policy_name = policy_name
        self.random_input = random_input
        self.events = []
        self.policy = None
        self.script = None
        self.event_count = event_count
        self.event_interval = event_interval
        self.replay_output = replay_output
        self.ablation_mode = ablation_mode
        self.dataset = dataset

        self.monkey = None

        if script_path is not None:
            f = open(script_path, 'r')
            script_dict = json.load(f)
            from .input_script import DroidBotScript
            self.script = DroidBotScript(script_dict)

        self.policy = self.get_input_policy(device, app, master)
        self.profiling_method = profiling_method

    def get_input_policy(self, device, app, master):
        print("Getting input policy:", self.policy_name)
        if self.policy_name == POLICY_NONE:
            input_policy = None
        elif self.policy_name == POLICY_MONKEY:
            input_policy = None
        elif self.policy_name in [POLICY_NAIVE_DFS, POLICY_NAIVE_BFS]:
            input_policy = UtgNaiveSearchPolicy(device, app, self.random_input, self.policy_name)
        elif self.policy_name in [POLICY_GREEDY_DFS, POLICY_GREEDY_BFS]:
            input_policy = UtgGreedySearchPolicy(device, app, self.random_input, self.policy_name)
        elif self.policy_name == POLICY_LLM_GUIDED:
            from .input_policy3 import LLM_Guided_Policy
            input_policy = LLM_Guided_Policy(device, app, self.random_input)
        elif self.policy_name == POLICY_AD:
            from .input_policy_ad import LLMAdHunterPolicy
            from droidbot.paths import EXPERIENCE_DB_PATH, STAGE1_SUMMARY_DIR, UTG_DIR
            stage1_result_path = STAGE1_SUMMARY_DIR / f"{os.path.basename(self.app.app_path)[:-4]}_stage1_summary.json"
            utg_js_path = UTG_DIR / f"{os.path.basename(self.app.app_path)[:-4]}_utg.js"
            
            experience_db_path = str(EXPERIENCE_DB_PATH)
            input_policy = LLMAdHunterPolicy(
                device=device,
                app=app,
                random_input=self.random_input,
                api_key=os.environ['GPT_API_KEY'],
                azure_endpoint=os.environ['GPT_API_URL'],
                stage1_result_path=stage1_result_path,
                stage1_utg_js_path=utg_js_path,
                cv_mode=self.device.cv_mode,
                experience_db_path=experience_db_path,
                ablation_mode=self.ablation_mode
            )
        elif self.policy_name == POLICY_REPLAY:
            input_policy = UtgReplayPolicy(device, app, self.replay_output)
        elif self.policy_name == POLICY_MANUAL:
            input_policy = ManualPolicy(device, app)
        else:
            self.logger.warning("No valid input policy specified. Using policy \"none\".")
            input_policy = None
        if isinstance(input_policy, UtgBasedInputPolicy):
            input_policy.script = self.script
            input_policy.master = master
        return input_policy

    def add_event(self, event):
        """
        add one event to the event list
        :param event: the event to be added, should be subclass of AppEvent
        :return:
        """
        if event is None:
            return
        self.events.append(event)

        event_log = EventLog(self.device, self.app, event, self.profiling_method)
        event_log.start()
        while True:
            time.sleep(self.event_interval)
            if not self.device.pause_sending_event:
                break
        event_log.stop()

    def start(self):
        """
        start sending event
        """
        self.logger.info("start sending events, policy is %s" % self.policy_name)

        try:
            if self.policy is not None:
                self.policy.start(self)
            elif self.policy_name == POLICY_NONE:
                self.device.start_app(self.app)
                if self.event_count == 0:
                    return
                while self.enabled:
                    time.sleep(1)
            elif self.policy_name == POLICY_MONKEY:
                throttle = self.event_interval * 1000
                monkey_cmd = "adb -s %s shell monkey %s --ignore-crashes --ignore-security-exceptions" \
                             " --throttle %d -v %d" % \
                             (self.device.serial,
                              "" if self.app.get_package_name() is None else "-p " + self.app.get_package_name(),
                              throttle,
                              self.event_count)
                self.monkey = subprocess.Popen(monkey_cmd.split(),
                                               stdout=subprocess.PIPE,
                                               stderr=subprocess.PIPE)
                monkey_timeout = DEFAULT_TIMEOUT  # 或者使用更合适的值
                start_time = time.time()
                
                # 使用非阻塞方式读取输出，带超时控制
                import select
                while self.monkey and self.monkey.poll() is None:
                    # 检查是否超时
                    if time.time() - start_time > monkey_timeout:
                        self.logger.warning(f"Monkey 测试超过 {monkey_timeout} 秒，强制终止")
                        self.stop()
                        break
                        
                    # 非阻塞方式检查输出
                    reads = [self.monkey.stdout]
                    readable, _, _ = select.select(reads, [], [], 1.0)
                    
                    if self.monkey.stdout in readable:
                        monkey_out_line = self.monkey.stdout.readline()
                        if not monkey_out_line:  # 读到EOF
                            break
                            
                        if not isinstance(monkey_out_line, str):
                            monkey_out_line = monkey_out_line.decode()
                        self.logger.info(monkey_out_line.rstrip())
                    
                    # 短暂休眠，避免CPU过载
                    time.sleep(0.1)
            
                # 确保进程已结束
                if self.monkey and self.monkey.poll() is None:
                    self.stop()
            elif self.policy_name == POLICY_MANUAL:
                self.device.start_app(self.app)
                while self.enabled:
                    keyboard_input = input("press ENTER to save current state, type q to exit...")
                    if keyboard_input.startswith('q'):
                        break
                    state = self.device.get_current_state()
                    if state is not None:
                        state.save2dir()
        except KeyboardInterrupt:
            pass
        finally:
            if hasattr(self.policy, 'tear_down'):
                self.logger.info("Tearing down input policy...")
                self.policy.tear_down()
        self.stop()
        self.logger.info("Finish sending events")

    def stop(self):
        """
        stop sending event
        """
        if self.monkey:
            if self.monkey.returncode is None:
                self.monkey.terminate()
            self.monkey = None
            pid = self.device.get_app_pid("com.android.commands.monkey")
            if pid is not None:
                self.device.adb.shell("kill -9 %d" % pid)
        self.enabled = False

