# MANA

## About
This repository contains the code for the system for the paper: MANA: Towards Efficient Mobile Ad Detection via Multimodal Agentic UI Navigation.

MANA is based on [DroidBot](https://github.com/honeynet/droidbot).

## How to install
Clone this repo and install with pip:
```
cd MANA
pip install -e .
pip install -r requirements.txt
```

## ⚡️Quick start
To quickly run MANA's core online workflow, we provide three sample APKs in the `res/apks` directory along with their corresponding offline priors JSON files in the `res/offline_results` directory. You can run the following commands directly to execute the workflow.
### Case#1: Hierarchy-based apps w/o VLM
```shell
droidbot -a "res/apks/D2A7645E7F9859F96E4B983101C369BF84D473EE3D14E987B84A4ABA49C93BD3.apk" -o "res/output/case1" -policy "ad-oriented"
```
![](assets/case1.gif)
### Case#2: Hierarchy-based apps with VLM
```shell
droidbot -a "res/apks/D24BFE4B47EE5798E337EE85BAD21FC5AF20BFBFC2DF0B007FA01C9AD322E6A4.apk" -o "res/output/case2" -policy "ad-oriented"
```
![](assets/case2.gif)
### Case#3: Canvas-based apps
```shell
python yolo_server.py
droidbot -a "res/apks/C7C8DDFD9245CA2B2CBDB076AC7BA8ED279BE983C3747858BB696F3A2CB32E27.apk" -o "res/output/case3" -policy "ad-oriented" -cv
```
![](assets/case3.gif)

## How to use
First, place the apk to be analyzed in the `res/apks` directory.
### Step1: Offline analysis
1. Static analysis
```shell
cd offline
python static.py
```
2. Dynamic probing
```shell
python dynamic.py
```
3. Integrate offline results
```shell
python postprocess.py
```
After the above steps are completed, the summary json file corresponding to the apk and the utg.js file should be stored respectively in the `res/offline_results` directory. Then we can proceed to the online navigation stage of step2.

### Step2: Online navigation
Set GPT_API_URL and GPT_API_KEY environment variables to your ChatGPT API url and key in start.py.

Start DroidBot with MANA's policy:

For hierarchy-based apps:
```
droidbot -a <path_to_apk> -o <output_dir> -policy "ad-oriented"
```
For canvas-based apps:
```
python yolo_server.py
droidbot -a <path_to_apk> -o <output_dir> -policy "ad-oriented" -cv
```