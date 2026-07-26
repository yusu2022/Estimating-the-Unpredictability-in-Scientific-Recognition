# 获取当前年月日

from datetime import datetime

def get_time():
    """
    返回当前时间 年月日时分秒
    """
    current_date = datetime.now()
    time_= f"{current_date.year}年{current_date.month}月{current_date.day}日{current_date.hour}时{current_date.minute}分{current_date.second}秒"
    return time_