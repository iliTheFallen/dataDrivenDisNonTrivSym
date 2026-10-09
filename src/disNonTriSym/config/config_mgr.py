"""
@file config_mgr.py
@brief Manages configuration settings for the application.

This module provides classes and methods for handling configuration options based 
on `composition pattern`. It includes a main `ConfigMgr` class that aggregates 
configuration settings from sub-config classes, that are `dataclass` type.

@author Ilker GURCAN
@date 2024-06-28
@version 0.0.1
@license MIT License

@details
Features of this module:
- Aggregation of configuration settings.
- Compatibility with data validation techniques.
- Export of all settings as a dictionary.

@section dependencies Dependencies
- Python 3.12+
- dataclasses
- os
- copy
- argparse
- yaml
- abc
-dataclasses

@section examples Examples
@code
# Usage example:
conf      = ConfigMgr()
dataConf  = DataConfig()
modelConf = ModelConfig()
conf.addConfig(dataConf)
conf.addConfig(modelConf)
args = conf.prepInpArgs()
@endcode
"""
import os
import json
import copy
import argparse
import yaml
from abc import abstractmethod
from dataclasses import dataclass, fields, is_dataclass

DEF_CONFIG   = 'config.yaml'
DEF_MAIN_DIR = os.getcwd()

class NonDefAction(argparse.Action):
    """
    Used to indicate whether the config option is specified on the command 
    line.
    """
    NON_DEF_SUFFIX = '_nonDefault'
    def __call__(
        self, 
        parser, 
        namespace, 
        values, 
        option_string=None
    ):
        setattr(namespace, self.dest, values)
        setattr(namespace, self.dest+NonDefAction.NON_DEF_SUFFIX, True)

class ConfigMgr(object):
    """
    Config manager that admits multiple sets of config options. Users may specify multiple 
    config option files in 'yaml' format through '--config' option. Priority, in order, is as follows:
        -Command line options,
        -Configuration files,
        -Default option values.
    """
    def __init__(
        self, 
        parserDescr = 'Discovering Non-trivial Continuous Symmetries for DE systems'
    ):
        self._parser = argparse.ArgumentParser(description=parserDescr)
        self._parser.add_argument(
            '--mainDir', 
            default=DEF_MAIN_DIR,
            action=NonDefAction,
            help='Absolute path to main directory'
        )

        self._parser.add_argument(
            '--config', 
            default=DEF_CONFIG,
            action=NonDefAction, 
            nargs='+', 
            help='Configuration files in yaml format to override the exising options'
        )

    def addConfig(self, conf):
        assert is_dataclass(conf) and not isinstance(conf, type), \
        (
            f"Configuration object should be of dataclass type!\n"
            f"It is of type: {type(conf)}"
        )
        for field in fields(conf):
            argName    = f"--{field.name}"
            fieldType  = field.type
            defaultVal = (
                field.default 
                if field.default != field.default_factory else None
            )
            helpText = field.metadata.get(
                "help", 
                f"Set the {field.name} option." # Default value
            )
            # If the field is a list type
            if (
                hasattr(fieldType, "__origin__") and 
                fieldType.__origin__ is list
            ):
                entryType = fieldType.__args__[0]
                self._parser.add_argument(
                    argName,
                    default=field.default_factory(),  # Use default factory for lists
                    nargs="+", 
                    type=entryType, 
                    action=NonDefAction, 
                    help=helpText,
                )
            elif fieldType is bool:
                # Boolean fields are added as flags
                self._parser.add_argument(
                    argName,
                    default=defaultVal, 
                    action="store_true" if not defaultVal else "store_false",
                    help=helpText,
                )
            else:
                self._parser.add_argument(
                    argName,
                    default=defaultVal, 
                    action=NonDefAction, 
                    type=fieldType,
                    help=helpText,
                )

    def _getYamlValue(self, doc, k):
        for confName in doc.keys():
            config   = doc[confName]
            isInYAML = k in config
            if isInYAML:
                return config[k]
        return None

    def _doReplaceWithYAML(self, configPath, args):
        with open(configPath, 'r') as f:
            doc = yaml.full_load(f)
            for k, v in vars(args).items():
                nonDefStr = k+NonDefAction.NON_DEF_SUFFIX
                yamlVal   = self._getYamlValue(doc, k)
                isInYAML  = not (yamlVal is None)
                # RSP nulls must reach fresh-run validation rather than silently
                # falling back to defaults. Other configuration semantics stay intact.
                if k in ("trainTest_rspStartGridSize", "trainTest_rspNumLevels"):
                    isInYAML = any(k in section for section in doc.values())
                if (
                    isInYAML and 
                    (
                        (isinstance(v, bool) and not v) or 
                        not hasattr(args, nonDefStr)
                    ) 
                ):
                    vars(args)[k] = yamlVal

    def prepInpArgs(self):
        args       = self._parser.parse_args()
        for conf in args.config:
            configPath = os.path.join(args.mainDir, conf)
            # User yaml file to override current values
            if os.path.exists(configPath):
                self._doReplaceWithYAML(configPath, args)
        # We do not need these temporary arguments anymore! Remove them!
        for k in list(vars(args)):
            nonDefStr = k+NonDefAction.NON_DEF_SUFFIX
            if hasattr(args, nonDefStr):
                delattr(args, nonDefStr)
        self._args = args
        return args

    def __str__(self):
        if hasattr(self, "_args"):
            argsDict = vars(self._args)
            rep = "\n".join(
                f"{key}: {value}" for key, value in argsDict.items()
            )
            return (
                f"{'*'*50}\n"
                f"{rep}\n"
                f"{'*'*50}"
            )
        return (
            f"{'*'*50}\n"
            f"Parser description:\n{self._parser.description}\n\n"
            f"{self._parser.format_help()}"
            f"{'*'*50}"
        )

    def saveConfig(self, fileName: str):
        assert fileName.lower().endswith('.json'), \
        (
            f"File to save configuration options should have '.json' as file extension, but "
            f"{fileName.split('.')[-1]} was found!"
        )
        with open(fileName, 'w', encoding='utf-8') as f:
            json.dump(self._args.__dict__, f, ensure_ascii=False, indent=4)
            f.flush()

