import logging
import socket
import subprocess
import time
import os
from datetime import datetime

import cv2
from .adapter import Adapter
import threading
import struct

MINICAP_REMOTE_ADDR = "localabstract:minicap"
ROTATION_CHECK_INTERVAL_S = 1 # Check rotation once per second


class MinicapException(Exception):
    """
    Exception in minicap connection
    """
    pass


class Minicap(Adapter):
    """
    a connection with target device through minicap.
    """
    def __init__(self, device=None):
        """
        initiate a minicap connection
        :param device: instance of Device
        :return:
        """
        self.logger = logging.getLogger(self.__class__.__name__)
        self.host = "localhost"

        if device is None:
            from droidbot.device import Device
            device = Device()
        self.device = device
        self.port = self.device.get_random_port()

        self.remote_minicap_path = "/data/local/tmp/minicap-devel"

        self.sock = None
        self.connected = False
        self.minicap_process = None
        self.banner = None
        self.width = -1
        self.height = -1
        self.orientation = -1

        self.last_screen = None
        self.last_screen_time = None
        self.last_views = []
        
        self.first_frame_event = threading.Event()

        self.last_rotation_check_time = datetime.now()

    def set_up(self):
        device = self.device

        try:
            minicap_files = device.adb.shell("ls %s 2>/dev/null" % self.remote_minicap_path).split()
            if "minicap.so" in minicap_files and ("minicap" in minicap_files or "minicap-nopie" in minicap_files):
                self.logger.debug("minicap was already installed.")
                return
        except:
            pass

        if device is not None:
            # install minicap
            import pkg_resources
            local_minicap_path = pkg_resources.resource_filename("droidbot", "resources/minicap")
            try:
                device.adb.shell("mkdir %s" % self.remote_minicap_path)
            except Exception:
                pass
            abi = device.adb.get_property('ro.product.cpu.abi')
            sdk = device.get_sdk_version()
            if sdk >= 16:
                minicap_bin = "minicap"
            else:
                minicap_bin = "minicap-nopie"
            minicap_bin_path = os.path.join(local_minicap_path, 'libs', abi, minicap_bin)
            device.push_file(local_file=minicap_bin_path, remote_dir=self.remote_minicap_path)
            minicap_so_path = os.path.join(local_minicap_path, 'jni', 'libs', f'android-{sdk}', abi, 'minicap.so')
            device.push_file(local_file=minicap_so_path, remote_dir=self.remote_minicap_path)
            self.logger.debug("minicap installed.")

    def tear_down(self):
        try:
            delete_minicap_cmd = "adb -s %s shell rm -r %s" % (self.device.serial, self.remote_minicap_path)
            p = subprocess.Popen(delete_minicap_cmd.split(), stderr=subprocess.PIPE, stdout=subprocess.PIPE)
            out, err = p.communicate()
        except Exception:
            pass
    
    # version2 connect：can work
    def connect(self):
        device = self.device
        display = device.get_display_info(refresh=True)
        # self.logger.info(f"Original display info: {display}")
        
        if 'width' not in display or 'height' not in display or 'orientation' not in display:
            self.logger.warning("Cannot get the size of current device.")
            return
        
        base_width = display['width']
        base_height = display['height']
        orientation = display['orientation']
        
        if orientation in [1, 3]:
            actual_width = max(base_width, base_height)
            actual_height = min(base_width, base_height)
        else:
            actual_width = min(base_width, base_height)
            actual_height = max(base_width, base_height)
        
        self.width = actual_width
        self.height = actual_height
        self.orientation = orientation * 90
        
        self.logger.info(f"Screen config: {actual_width}x{actual_height}, orientation: {self.orientation}°")

        self.first_frame_event.clear()
        self.last_screen = None
        self.last_views = None
        
        size_opt = "%dx%d@%dx%d/%d" % (actual_width, actual_height, actual_width, actual_height, self.orientation)

        self.logger.info(f"Minicap size option: {size_opt}")
        
        grant_minicap_perm_cmd = "adb -s %s shell chmod -R a+x %s" % \
                                (device.serial, self.remote_minicap_path)
        start_minicap_cmd = "adb -s %s shell LD_LIBRARY_PATH=%s %s/minicap -P %s" % \
                            (device.serial, self.remote_minicap_path, self.remote_minicap_path, size_opt)
        self.logger.debug("starting minicap: " + start_minicap_cmd)

        p = subprocess.Popen(grant_minicap_perm_cmd.split(), stderr=subprocess.PIPE, stdout=subprocess.PIPE)
        out, err = p.communicate()
        if err:
            self.logger.warning(f"Grant permission error: {err.decode()}")

        self.minicap_process = subprocess.Popen(start_minicap_cmd.split(),
                                                stdin=subprocess.PIPE, 
                                                stdout=subprocess.PIPE,
                                                stderr=subprocess.PIPE)
        time.sleep(3)
        
        if self.minicap_process.poll() is not None:
            stdout, stderr = self.minicap_process.communicate()
            self.logger.error(f"Minicap process exited early. stdout: {stdout.decode()}, stderr: {stderr.decode()}")
            return
        
        self.logger.debug("minicap process started successfully.")

        try:
            # forward host port to remote port
            forward_cmd = "adb -s %s forward tcp:%d %s" % (device.serial, self.port, MINICAP_REMOTE_ADDR)
            self.logger.debug(f"Port forwarding: {forward_cmd}")
            subprocess.check_call(forward_cmd.split())
            
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(10) 
            self.sock.connect((self.host, self.port))
            self.logger.info("Socket connected successfully")
            
            import threading
            listen_thread = threading.Thread(target=self.listen_messages)
            listen_thread.daemon = True
            listen_thread.start()
            self.logger.info("Listening thread started")

            event_set = self.first_frame_event.wait(timeout=5)
            
            if not event_set:
                self.logger.error("Timeout: Did not receive the first frame from minicap within 5 seconds.")
                self.disconnect()
                raise MinicapException("Minicap first frame timeout.")

            self.logger.info("First frame received. Connection successful.")
            
        except socket.error as e:
            self.connected = False
            self.logger.error(f"Socket connection failed: {e}")
            raise MinicapException()
        except Exception as e:
            self.connected = False
            self.logger.error(f"Unexpected error during connection: {e}")
            raise MinicapException()


    def listen_messages(self):
        self.logger.debug("start listening minicap images ...")
        CHUNK_SIZE = 4096

        readBannerBytes = 0
        bannerLength = 2
        readFrameBytes = 0
        frameBodyLength = 0
        frameBody = bytearray()
        banner = {
            "version": 0,
            "length": 0,
            "pid": 0,
            "realWidth": 0,
            "realHeight": 0,
            "virtualWidth": 0,
            "virtualHeight": 0,
            "orientation": 0,
            "quirks": 0,
        }

        local_sock = self.sock
        try:
            local_sock.settimeout(5)
        except Exception:
            pass

        self.connected = True
        while self.connected:
            try:
                chunk = local_sock.recv(CHUNK_SIZE)
            except socket.timeout:
                continue
            except Exception as e:
                self.logger.info(f"Socket recv error, listener exiting: {e}")
                break

            if not chunk:
                self.logger.info("Socket closed (empty recv), listener exiting.")
                break

            chunk = bytearray(chunk)
            if not chunk:
                continue
            chunk_len = len(chunk)
            cursor = 0
            while cursor < chunk_len and self.connected:
                if readBannerBytes < bannerLength:
                    if readBannerBytes == 0:
                        banner['version'] = chunk[cursor]
                    elif readBannerBytes == 1:
                        banner['length'] = bannerLength = chunk[cursor]
                    elif 2 <= readBannerBytes <= 5:
                        banner['pid'] += (chunk[cursor] << ((readBannerBytes - 2) * 8))
                    elif 6 <= readBannerBytes <= 9:
                        banner['realWidth'] += (chunk[cursor] << ((readBannerBytes - 6) * 8))
                    elif 10 <= readBannerBytes <= 13:
                        banner['realHeight'] += (chunk[cursor] << ((readBannerBytes - 10) * 8))
                    elif 14 <= readBannerBytes <= 17:
                        banner['virtualWidth'] += (chunk[cursor] << ((readBannerBytes - 14) * 8))
                    elif 18 <= readBannerBytes <= 21:
                        banner['virtualHeight'] += (chunk[cursor] << ((readBannerBytes - 18) * 8))
                    elif readBannerBytes == 22:
                        banner['orientation'] += chunk[cursor] * 90
                    elif readBannerBytes == 23:
                        banner['quirks'] = chunk[cursor]

                    cursor += 1
                    readBannerBytes += 1
                    if readBannerBytes == bannerLength:
                        self.banner = banner
                        self.logger.debug("minicap initialized: %s" % banner)

                elif readFrameBytes < 4:
                    frameBodyLength += (chunk[cursor] << (readFrameBytes * 8))
                    cursor += 1
                    readFrameBytes += 1
                else:
                    if chunk_len - cursor >= frameBodyLength:
                        frameBody += chunk[cursor: cursor + frameBodyLength]
                        self.handle_image(frameBody)
                        cursor += frameBodyLength
                        frameBodyLength = readFrameBytes = 0
                        frameBody = bytearray()
                    else:
                        frameBody += chunk[cursor:]
                        frameBodyLength -= chunk_len - cursor
                        # readFrameBytes += chunk_len - cursor
                        cursor = chunk_len
        print("[CONNECTION] %s is disconnected" % self.__class__.__name__)


    def handle_image(self, frameBody):
        # Sanity check for JPG header, only here for debugging purposes.
        if frameBody[0] != 0xFF or frameBody[1] != 0xD8:
            self.logger.warning("Frame body does not start with JPG header")
        self.last_screen = frameBody
        self.last_screen_time = datetime.now()
        self.last_views = None
        self.logger.debug("Received an image at %s" % self.last_screen_time)
        if not self.first_frame_event.is_set():
            self.first_frame_event.set()
        self.check_rotation()


    def check_rotation(self):
        current_time = datetime.now()
        if (current_time - self.last_rotation_check_time).total_seconds() < ROTATION_CHECK_INTERVAL_S:
            return

        display = self.device.get_display_info(refresh=True)
        if 'orientation' in display:
            cur_orientation = display['orientation'] * 90
            if cur_orientation != self.orientation:
                base_width = display['width']
                base_height = display['height']
                
                if display['orientation'] in [1, 3]:
                    new_width = max(base_width, base_height)
                    new_height = min(base_width, base_height)
                else:
                    new_width = min(base_width, base_height)
                    new_height = max(base_width, base_height)
                
                old_size = f"{self.width}x{self.height}"
                self.width = new_width
                self.height = new_height
                self.orientation = cur_orientation
                
                
                self.logger.info(f"Orientation changed: {old_size} -> {new_width}x{new_height}")
                self.device.handle_rotation()
                
        self.last_rotation_check_time = current_time

    def check_connectivity(self):
        """
        check if droidbot app is connected
        :return: True for connected
        """
        self.logger.info(f"self connected situation: {self.connected}")
        if not self.connected:
            return False
        if self.last_screen_time is None:
            return False
        return True

    def disconnect(self):
        """
        disconnect telnet
        """
        self.connected = False
        if self.sock is not None:
            try:
                try:
                    self.sock.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
                self.sock.close()
            except Exception as e:
                print(e)
            finally:
                self.sock = None
        if self.minicap_process is not None:
            try:
                self.minicap_process.terminate()
            except Exception as e:
                print(e)
        try:
            forward_remove_cmd = "adb -s %s forward --remove tcp:%d" % (self.device.serial, self.port)
            p = subprocess.Popen(forward_remove_cmd.split(), stderr=subprocess.PIPE, stdout=subprocess.PIPE)
            out, err = p.communicate()
        except Exception as e:
            print(e)



    def get_views(self):
        """
        get UI views using cv module
        opencv-python need to be installed for this function
        :return: a list of views
        """
        if not self.last_screen:
            self.logger.warning("last_screen is None")
            return None, None
        if self.last_views:
            return self.last_views, None

        from . import cv
        img = cv.load_image_from_buf(self.last_screen)
        
        actual_height, actual_width = img.shape[:2]
        
        if actual_width != self.width or actual_height != self.height:
            
            if actual_width == self.height and actual_height == self.width:
                img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                actual_height, actual_width = img.shape[:2]
            else:
                self.width = actual_width
                self.height = actual_height
        
        view_bounds = cv.find_views_merge(img)
        
        root_view = {
            "class": "CVViewRoot",
            "bounds": [[0, 0], [actual_width, actual_height]],
            "enabled": True,
            "temp_id": 0
        }
        views = [root_view]
        temp_id = 1
        
        for x, y, w, h in view_bounds:
            x = max(0, min(x, actual_width))
            y = max(0, min(y, actual_height))
            x2 = max(x, min(x + w, actual_width))
            y2 = max(y, min(y + h, actual_height))
            
            if x2 > x and y2 > y:
                view = {
                    "class": "CVView",
                    "bounds": [[x, y], [x2, y2]],
                    "enabled": True,
                    "temp_id": temp_id,
                    "signature": cv.calculate_dhash(img[y:y2, x:x2]),
                    "parent": 0,
                    "children": []
                }
                views.append(view)
                temp_id += 1
        
        root_view["children"] = list(range(1, temp_id))
        

        output_path = self._visualize_views(views, img)
        self.last_views = views
        return views, output_path

    def _visualize_views(self, views, img):
        try:
            output_dir = os.path.join(self.device.output_dir, "cv_views")
            os.makedirs(output_dir, exist_ok=True)
            
            vis_img = img.copy()
            
            for i, view in enumerate(views):
                if i == 0:
                    continue
                    
                x1, y1 = view['bounds'][0]
                x2, y2 = view['bounds'][1]
                
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 0, 255), 4)
                
                font_size = 1.5
                font_thickness = 3
                
                label = f"#{i}"
                (label_width, label_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, font_size, font_thickness)
                
                cv2.rectangle(
                    vis_img, 
                    (x1, y1 - label_height - 10), 
                    (x1 + label_width + 10, y1), 
                    (0, 0, 0), 
                    -1
                )
                
                cv2.putText(
                    vis_img, 
                    label, 
                    (x1 + 5, y1 - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    font_size, 
                    (255, 255, 255),
                    font_thickness
                )
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(output_dir, f"cv_views_{timestamp}.png")
            cv2.imwrite(output_path, vis_img)
            
            return output_path
        except Exception as e:
            self.logger.warning(f"Failed to visualize views: {e}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    minicap = Minicap()
    try:
        minicap.set_up()
        minicap.connect()
    except:
        minicap.disconnect()
        minicap.tear_down()
        minicap.device.disconnect()
