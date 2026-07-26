import cx_Oracle
from sqlalchemy import create_engine,types
import pandas as pd
from tqdm import tqdm

# 环境设置
lib_dir="D:/wtj/instantclient_23_5"
cx_Oracle.init_oracle_client(lib_dir=lib_dir)

oracle_connection_string = 'oracle+cx_oracle://USERS_ZHENG_YUNING:123456@114.212.160.214:1521/IM'
engine = create_engine(oracle_connection_string)

def judge_fomat(df, type_):
    # 判断df格式
    if type_ == 'uspto':
        assert list(df.columns) == ['patent_id','AI_predicts'], "格式存在问题，该表的columns应该为['patent_id','AI_predicts']！"
    elif type_ == 'pgpub':
        assert list(df.columns) == ['pgpub_id','AI_predicts'], "格式存在问题，该表的columns应该为['pgpub_id','AI_predicts']！"
    else:
        assert 1==0, f"{type_}不在预定义类型中！"
        
def judge_is_exists(engine, table_name):
    # 判断表是否已经存在
    query = f'''
    SELECT COUNT(*)
    FROM USER_TABLES
    WHERE TABLE_NAME = '{table_name.upper()}'
    '''
    assert pd.read_sql(query, engine).iloc[0,0] == 0, f'{table_name.upper()}已经在数据库中存在！'
    
def to_oracle(engine, df, table_name):
    # 判断表是否已经存在（防止重名）
    table_name = table_name.upper()
    judge_is_exists(engine, table_name)
    
    dtyp = {c:types.VARCHAR(df[c].str.len().max()) for c in df.columns[df.dtypes == 'object'].tolist()}
    dtyp['AI_predicts'] = types.DECIMAL(18,10)
    chunk = 100000
    begin = 0
    for i in tqdm(range(len(df)//chunk+1), desc=f'导入{table_name}'):
        df.loc[begin:begin+chunk].to_sql(table_name, con=engine, if_exists='append', index=False, index_label=None, dtype=dtyp)
        begin += chunk

def read_oracle(query, engine):
    return pd.read_sql(query, engine)