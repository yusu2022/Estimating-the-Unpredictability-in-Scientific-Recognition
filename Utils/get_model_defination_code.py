# 本文件定义了根据模型类来打印其源码及其子模块源码的方法
# 不允许在模型还在运行的情况下更改模型代码，这样会导致记录的是最新的代码而非运行版本的代码

import inspect

def get_sub_modules(dic_modules, dic_globals):
    mds=set()
    for k in dic_modules:
        name_ = dic_modules[k]._get_name()
        if name_ in dic_globals:
            mds.add(name_)
            mds.update(get_sub_modules(dic_modules[k]._modules, dic_globals))
        elif name_ in ['ModuleList','Sequential']:
            mds.update(get_sub_modules(dic_modules[k]._modules, dic_globals))
    return mds

def get_model_defination_code(dic_global_modules: dict, model, model_name, path_: str):
    '''
    将指定的model及其子模块原始的类代码打印到某位置
    dic_global_modules 全局模块字典
    model 模型
    path_ 打印路径
    '''

    # mds1 = [md._get_name() for md in model._modules.values()]
    # mds2 = [v._get_name() for k in model._modules.keys() if model._modules[k]._get_name() == 'ModuleList' for v in model._modules[k]]
    # mds = set([_ for _ in mds1+mds2 if _ in dic_global_modules])
    mask_names = ['BertModel', 'BertEmbeddings', 'BertEncoder', 'AutoTokenizer', 
                  'BCEWithLogitsLoss', 'CrossEntropyLoss', 'MSELoss',
                  'BertPreTrainedModel', 'ACT2FN']
    mds = get_sub_modules(model._modules, dic_global_modules)
    
    classes=[dic_global_modules.get(name_) for name_ in mds if name_ not in mask_names]+[dic_global_modules.get(model_name)]

    code=""

    for cls_ in classes:
        code += inspect.getsource(cls_) + '\n'

    with open(path_+"/code.py", "w", encoding="utf-8") as f:
        f.write(code)