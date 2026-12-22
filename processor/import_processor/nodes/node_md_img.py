import base64
import os
import re
import sys
from mimetypes import guess_type
from pathlib import Path
from typing import Dict, Tuple


from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from minio.deleteobjects import DeleteObject

from common.config.lm_config import lm_config
from common.config.minio_config import minio_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.clients.minio_utils import get_minio_client
from utils.lm.lm_utils import get_llm_client
from utils.load_prompt import load_prompt
from utils.rate_limit_utils import apply_api_rate_limit
from utils.task_utils import add_done_task, add_running_task

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}

def is_supported_image(filename: str) -> bool:
    """
    判断文件是否为MinIO支持的图片格式（后缀不区分大小写）
    :param filename: 文件名（含后缀）
    :return: 支持返回True，否则False
    """
    return os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS

@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state)-> Tuple[str, Path, Path]:
    """
       提取和校验内容,并且返回图片的地址
       :param state:
       :return: 返回md内容,md地址,images地址
       """
    # 1.获取md地址 md_path
    md_path = state.get('md_path')
    if not md_path:
        logger.error("md_path变量为空!")
        raise ValueError("md_path变量为空!")

    md_path_obj = Path(md_path)
    # 判断文件是否真的存在
    if not md_path_obj.is_file():
        logger.error(f"{md_path_obj}不存在!")
        raise FileNotFoundError(f"{md_path_obj}不存在!")

    # 2.获取读取md_content
    md_content = md_path_obj.read_text(encoding='utf-8')
    state['md_content'] = md_content

    # 3.拼接图片存储地址
    md_images_dir_obj = md_path_obj.parent / "images"

    return md_content, md_path_obj, md_images_dir_obj

@step_log("step_2_scan_images")
def step_2_scan_images(md_content:str, md_images_dir_obj: Path)-> list[tuple[str, Path, tuple[str, str]]]:
    """
    扫描 MD 文档中的图片，匹配本地图片文件，并截取图片上下文（前后100字符）
    :param md_content: Markdown 原文内容
    :param md_images_dir_obj: 图片所在目录（Path 对象）
    :return: 列表 -> [(图片文件名, 图片完整路径, (上文, 下文))]
    """
    # 存储最终处理好的图片信息
    image_info_list = []

    # 使用 pathlib 遍历目录（现代、安全、自带完整路径）
    for image_file_obj in md_images_dir_obj.iterdir():
        # 图片文件名（如：test.png）
        img_name = image_file_obj.name
        img_path = str(image_file_obj)

        # 过滤非图片格式
        if not is_supported_image(img_name):
            logger.warning(f"文件 {img_name} 不是支持的图片格式，已跳过。")
            continue
        # 正则匹配 MD 中的图片语法：![...](...图片名...)
        # re.escape 处理文件名中带特殊字符（如括号、点）导致正则爆炸的问题
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(img_name) + r".*?\)")
        search_match = pattern.search(md_content)
        if not search_match:
            logger.warning(f"MD 内容中未找到图片 {img_name} 的引用，已跳过。")
            continue
        # 找到了 这里有一张图 [!] [示意图](images/demo(1).png [)] 再来一张
        start = search_match.start()
        end = search_match.end()

        pre_context = md_content[max(0, start - 100):start]
        post_context = md_content[end:min(len(md_content), end + 100)]
        logger.debug(f"{img_name}在md_content被引用,引用的位置:{start}:{end},截取的上文:{pre_context} , 下文:{post_context}")

        image_info_list.append((img_name, img_path, (pre_context, post_context)))

    return image_info_list

@step_log("step_3_image_summary")
def step_3_image_summary(img_info_list, root_folder:str)-> Dict[str, str]:
    """
    调用视觉模型对图片进行总结，返回图片名与总结内容的字典
    :param img_info_list: [(图片文件名, 图片完整路径, (上文, 下文))]
    :param root_folder: 文件名 -> 提示词需要
    :return: {图片文件名: 总结内容}
    """
    summary_image_dict: dict[str, str] = {}
    # 1.准备模型对象
    vl_model = get_llm_client(model=lm_config.vl_model)
    # 2.循环image_info_list数据,获取每一张图片的信息
    for img_name, img_path, image_content in img_info_list:
        # 3.循环里,将图片的信息拼接成提示词
        # 视觉模型->初步知道-> 1. 图片 2.文本
        image_prompt_text = load_prompt('image_summary',root_folder=root_folder,image_content=image_content)
        image_path_obj: Path = Path(img_path)
        image_base_str:str = base64.b64encode(image_path_obj.read_bytes()).decode('utf-8')
        message = HumanMessage(
            content = [
                {
                    'type': 'image_url',
                    'image_url':{'url':f'data:{guess_type(img_name)[0]};base64,{image_base_str}'},

                },
                {'type': 'text', 'text': image_prompt_text}
            ]
        )
        # 4.调用视觉模型获取结果
        # 调用链 chains
        chains = vl_model | StrOutputParser()
        # 添加范围内限制
        apply_api_rate_limit()
        image_summary = chains.invoke([message])

        # 5.结果拼接到字典数据中
        summary_image_dict[img_name] = image_summary
        logger.debug(f"完成:{img_name}的视觉识别,对应的含义:{image_summary}")
    # 6.循环外返回字典数据
    return summary_image_dict

@step_log('step_4_upload_images_get_url')
def step_4_upload_images_get_url(image_info_list:list[tuple[str,str,tuple[str,str]]], stem:str)->dict[str,str]:
    """
      上传文件,并获取文件的访问url地址!!
    :param image_info_list:
    :param stem:
    :return:
    """
    # 1.删除minio中对应的文件的所有图片
    minio_client = get_minio_client()
    # 先查询 [失败]  image_dir ->  /upload-images
    list_object = minio_client.list_objects(
        bucket_name=minio_config.bucket_name,
        prefix=minio_config.minio_img_dir[1:]+'/'+stem,
        recursive=True

    )
    delete_object_list = [DeleteObject(obj.object_name) for obj in list_object]

    errors = minio_client.remove_objects(
        bucket_name=minio_config.bucket_name,
        delete_object_list=delete_object_list
    )
    for error in errors:
        logger.warning(f"删除图片出现问题:{error}")
    # 2.重新上传本次对应的文件
    image_url_dict:dict[str,str] = {}
    for image_name,image_path,_ in image_info_list:
        try:
            minio_client.fput_object(
                bucket_name=minio_config.bucket_name,
                object_name=minio_config.minio_img_dir+'/'+stem+'/'+image_name,
                file_path=image_path,
                content_type=guess_type(image_name)[0]
            )
            url =  f"http://{minio_config.endpoint}/{minio_config.bucket_name}{minio_config.minio_img_dir}/{stem}/{image_name}"
            image_url_dict[image_name]=url
            logger.debug(f"{image_name}已经完成上传,对应的地址为:{url}")
        except Exception as e:
            logger.warning(f"{image_name}上传失败,跳过,继续下一张图片传递!!")

    return image_url_dict

@step_log('step_5_md_content_image_replace')
def step_5_md_content_image_replace(md_content:str, summary_image_dict:dict[str,str], image_url_dict:dict[str,str])->str:
    """
      完成md_content的内的图片替换
    :param old_md_content: 原md的内容
    :param summary_image_dict: 图片和对应的描述
    :param image_url_dict: 图片和对应的地址
    :return: 替换后的md_content内容
    """
    # 1. 循环处理 对应图片的字典
    # 思考: 必须有含义,可以给模型提供答案支撑, 光有地址,没有任何意义!!
    for image_name,image_summary in summary_image_dict.items():
        # 2. 获取每张图片的信息 -> image_name summary url
        image_url = image_url_dict.get(image_name)
        # 3. 定义匹配正则
        reg = re.compile(r"\!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)")
        # 4. 使用正则内容进行替换 -> 接收替换后的结果即可
        # ![描述](http://)
        # sub(要替换入的字符 -> 包含 / 分组匹配符号 , 一定会出现匹配错误!!  ) -> 解决 -> sub大哥 / 这就是一个普通的符号 直接匹配就行了
        # 解决: sub( 直接放字符 -> 检查 /  | 匿名函数  调用函数 -> 返回值,他是不处理的!!)
        md_content = reg.sub(lambda _:f"![{image_summary}]({image_url})",md_content)
        logger.debug(f"已经完成:{image_name}图片的替换,替换入的描述:{image_summary},替换的地址:{image_url}")
    return md_content

@step_log('step_6_backup_new_md_content')
def step_6_backup_new_md_content(md_content_new, md_path_obj):
    """
      完成新的md_content备份
      备份的命名: 烫金机的使用手册.md -> 烫金机的使用手册_new.md -> state md_path
    :param md_content_new: 新内容
    :param md_path_obj: 原文件对象
    :return: 新文件的地址
    """
    # 1. 获取新的Path对象
    # Path  Path() -> 当前文件夹  Path(../info.txt)  Path(c://xxx) ||  函数创建  rename(with_name)
    md_path_obj_new:Path = md_path_obj.with_name(f'{md_path_obj.stem}_new.md')
    # 2. 向新的对象写入文件md_content_new
    md_path_obj_new.write_text(data = md_content_new,encoding='utf-8')
    logger.info(f"已经将新的md_content内容备份到:{str(md_path_obj_new)}")
    # 3. 返回新的Path对象
    return md_path_obj_new


@node_log("node_md_img")
def node_md_img(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 图片处理 (node_md_img) 处理 Markdown 中的图片资源 (Image)。
    """
    # 进行任务和日志处理
    add_running_task(state['task_id'], 'node_md_img')

    # 1. 获取和校验参数
    md_content,md_path_obj,md_images_dir_obj = step_1_validate_and_get_data(state)
    # 2. 校验是否有图片
    # (not md_images_dir_obj.is_dir()) images 不是文件夹或者不存在 True
    # 存在 false - 里面有没有东西 有 true | false
    if (not md_images_dir_obj.is_dir()) or len(list(md_images_dir_obj.iterdir())) == 0:
        # 不存在或者是文件 -> true
        # 存在是文件夹  or  没有没有文件 -> false
        logger.info(f"{md_path_obj}对应的md,没有图片内容,无需后续处理,直接跳出!!")
        return state

    # 3. 获取图片的信息和上下文
    # list((图片名,图片地址,(前缀,后缀)))  =  scan_images(md_content,md_images_dir_obj)
    img_info_list: list[tuple[str, Path, tuple[str, str]]] = step_2_scan_images(md_content, md_images_dir_obj)

    # 每张图片 ->  图片名 图片的完整地址  pre = xxxxxxxxx  post = jjjjjjjjjjjjjjjjj
    # 4. 调用视觉模型 image_info_list [图片名,图片地址,上下文] -> {图片名:总结内容}
    summary_image_dict: dict[str, str] = step_3_image_summary(img_info_list,md_path_obj.stem)

    # 5. 将图片信息传递到minio的服务器,并获取图片和对应的网络地址
    # {image_name:http...}
    image_url_dict : dict[str,str] = step_4_upload_images_get_url(img_info_list,md_path_obj.stem)

    # 6. 原md_content内图片 ![](./xx) -> ![图片的描述](图片的网络地址)
    # summary_image_dict -> image_name : 图片的描述  image_url_dict  image_name : url
    md_content_new : Path = step_5_md_content_image_replace(md_content,summary_image_dict,image_url_dict)

    # 7. 将md_content_new进行磁盘化备份(1.新和旧进行对比测试 2.后续节点md_content内容丢失->再次读取)
    md_path_obj_new:Path = step_6_backup_new_md_content(md_content_new,md_path_obj)

    # 8. 更新state
    state['md_content'] = md_content_new
    state['md_path'] = str(md_path_obj_new)
    # 9. 返回目标结果即可
    add_done_task(state['task_id'], 'node_md_img')

    return state


if __name__ == "__main__":
    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from utils.path_util import PROJECT_ROOT
    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")

    # 测试MD文件路径（需手动将测试文件放入对应目录）
    test_md_name = os.path.join(r"output\hak180产品安全手册", "hak180产品安全手册.md")
    test_md_path = os.path.join(PROJECT_ROOT, test_md_name)

    # 校验测试文件是否存在
    if not os.path.exists(test_md_path):
        logger.error(f"本地测试 - 测试文件不存在：{test_md_path}")
        logger.info("请检查文件路径，或手动将测试MD文件放入项目根目录的output目录下")
    else:
        # 构造测试状态对象，模拟流程入参
        test_state = {
            "md_path": test_md_path,
            "task_id": "test_task_123456",
            "md_content": ""
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")
