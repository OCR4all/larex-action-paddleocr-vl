# SPDX-License-Identifier: MIT
import pickle

import numpy as np

from larex_action.weights import expand_classes


def test_new_characters_are_inserted_before_the_space_class(tmp_path):
    characters = 3
    ctc = characters + 2
    gtc = characters + 6
    params = {
        'head.ctc_head.fc.weight': np.arange(2 * ctc, dtype=np.float32).reshape(2, ctc),
        'head.ctc_head.fc.bias': np.arange(ctc, dtype=np.float32),
        'head.gtc_head.embedding.embedding.weight': np.arange(gtc * 2, dtype=np.float32).reshape(gtc, 2),
        'head.gtc_head.tgt_word_prj.weight': np.arange(2 * gtc, dtype=np.float32).reshape(2, gtc),
        'backbone.conv.weight': np.ones((ctc, ctc), dtype=np.float32),
        'StructuredToParameterName@@': {'a': 'b'},
    }
    source = tmp_path / 'source.pdparams'
    target = tmp_path / 'target.pdparams'
    source.write_bytes(pickle.dumps(params))

    assert expand_classes(source, target, characters, 2) == 4

    expanded = pickle.loads(target.read_bytes())
    weight = expanded['head.ctc_head.fc.weight']
    assert weight.shape == (2, ctc + 2)
    np.testing.assert_array_equal(weight[:, :4], params['head.ctc_head.fc.weight'][:, :4])
    np.testing.assert_array_equal(weight[:, -1], params['head.ctc_head.fc.weight'][:, -1])
    bias = expanded['head.ctc_head.fc.bias']
    np.testing.assert_array_equal(bias[[0, 1, 2, 3, 6]], params['head.ctc_head.fc.bias'])
    embedding = expanded['head.gtc_head.embedding.embedding.weight']
    assert embedding.shape == (gtc + 2, 2)
    np.testing.assert_array_equal(embedding[:7], params['head.gtc_head.embedding.embedding.weight'][:7])
    np.testing.assert_array_equal(embedding[-2:], params['head.gtc_head.embedding.embedding.weight'][-2:])
    assert expanded['head.gtc_head.tgt_word_prj.weight'].shape == (2, gtc + 2)
    assert expanded['backbone.conv.weight'].shape == (ctc, ctc)
    assert expanded['StructuredToParameterName@@'] == {'a': 'b'}


def test_unchanged_dictionary_keeps_the_weights(tmp_path):
    params = {'head.ctc_head.fc.bias': np.arange(5, dtype=np.float32)}
    source = tmp_path / 'source.pdparams'
    source.write_bytes(pickle.dumps(params))
    expand_classes(source, tmp_path / 'target.pdparams', 3, 0)
    np.testing.assert_array_equal(
        pickle.loads((tmp_path / 'target.pdparams').read_bytes())['head.ctc_head.fc.bias'],
        params['head.ctc_head.fc.bias'],
    )
