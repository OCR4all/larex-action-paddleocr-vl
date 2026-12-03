# SPDX-License-Identifier: MIT
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

runner = importlib.import_module('larex_action.runner')

ACTION = yaml.safe_load((Path(__file__).parents[1] / 'action.yml').read_text())
PARAMETERS = ACTION['parameters']


def action_input(**parameters):
    return SimpleNamespace(target_selection=None, parameters=parameters)


def test_defaults_match_the_runner():
    assert runner._task(action_input()) == PARAMETERS['mode']['default']
    assert runner._layout_threshold(action_input()) == PARAMETERS['layoutThreshold']['default']
    assert runner._text_index(action_input()) == PARAMETERS['textIndex']['default']


def test_every_mode_is_accepted():
    for choice in PARAMETERS['mode']['allowedValues']['values']:
        assert runner._task(action_input(mode=choice['value'])) == choice['value']


def test_threshold_range_matches():
    threshold = PARAMETERS['layoutThreshold']
    assert runner._layout_threshold(action_input(layoutThreshold=threshold['min'])) == threshold['min']
    assert runner._layout_threshold(action_input(layoutThreshold=threshold['max'])) == threshold['max']


def test_text_index_minimum_matches():
    minimum = PARAMETERS['textIndex']['min']
    assert runner._text_index(action_input(textIndex=minimum)) == minimum
    with pytest.raises(ValueError):
        runner._text_index(action_input(textIndex=minimum - 1))


def test_xml_is_required_for_scoped_targets():
    scoped = [target for target in ACTION['targets'] if target != 'PAGE']
    assert ACTION['inputs']['xml']['requiredForTargets'] == scoped
    assert set(ACTION['outputs']['xml']['overwrites']) == set(ACTION['targets'])
