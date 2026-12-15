"""Test the unified CLI and artifact safety."""
import json
import subprocess
import sys
import numpy as np
import pytest
import main
from scripts import run_baseline, compare_models, run_cross_validation, tune_models, run_experiment, verify_artifacts
from src import data_loader, model_persistence


def test_help_works_from_other_directory(tmp_path):
    result = subprocess.run([sys.executable, str(main.ROOT/'main.py'), '--help'], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0 and '--predict' in result.stdout and '--verify' in result.stdout


def test_dispatch_routes_all_experiment_commands(monkeypatch, tmp_path):
    called = []
    for flag, module in [('baseline',run_baseline),('compare',compare_models),('cv',run_cross_validation),('tune',tune_models),('train',run_experiment)]:
        monkeypatch.setattr(module,'main',lambda name=flag: called.append(name))
        main.dispatch(main.parse_args(['--'+flag]),tmp_path)
    assert called == ['baseline','compare','cv','tune','train']


def test_explore_routes(monkeypatch,tmp_path):
    calls=[]
    monkeypatch.setattr(data_loader,'load_data',lambda:'digits')
    monkeypatch.setattr(data_loader,'explore_data',lambda d:calls.append(d))
    monkeypatch.setattr(data_loader,'visualize_data',lambda d,show:calls.append((d,show)))
    main.dispatch(main.parse_args(['--explore','--no-show']),tmp_path)
    assert calls==['digits',('digits',False)]


def test_predict_inputs(monkeypatch,tmp_path):
    class FakeModel:
        def predict(self,X):
            assert X.shape==(1,64)
            return np.array([7])
    monkeypatch.setattr(model_persistence,'load_recorded_model',lambda root:FakeModel())
    assert main.predict_digit(tmp_path,sample_index=0)==7
    assert main.predict_digit(tmp_path,pixels=[0]*64)==7
    with pytest.raises(ValueError,match='Sample index'):
        main.predict_digit(tmp_path,sample_index=-1)
    with pytest.raises(ValueError,match='64 finite'):
        main.predict_digit(tmp_path,pixels=[float('nan')]*64)


def test_training_overwrite_guard(monkeypatch,tmp_path):
    (tmp_path/'models').mkdir()
    artifact=tmp_path/'models/best_model.joblib'; artifact.write_bytes(b'original')
    called=[]
    monkeypatch.setattr(run_experiment,'main',lambda:called.append(True))
    with pytest.raises(ValueError,match='Existing experiment artifacts'):
        main.dispatch(main.parse_args(['--train']),tmp_path)
    assert not called
    main.dispatch(main.parse_args(['--train','--overwrite']),tmp_path)
    assert called==[True] and artifact.read_bytes()==b'original'


def test_verification_routes(monkeypatch,tmp_path):
    called=[]
    monkeypatch.setattr(verify_artifacts,'verify',lambda root,reports_only:called.append((root,reports_only)))
    main.dispatch(main.parse_args(['--verify']),tmp_path)
    main.dispatch(main.parse_args(['--reports-only']),tmp_path)
    assert called==[(tmp_path,False),(tmp_path,True)]


def test_results_without_model_loading(tmp_path,capsys):
    reports=tmp_path/'experiments'; reports.mkdir()
    (reports/'best_model_info.json').write_text(json.dumps({'selected_model':'svm','cv_macro_f1':.9812}))
    (reports/'final_test_metrics.json').write_text(json.dumps({'accuracy':.975,'macro_f1':.9748,'correct':351,'samples':360}))
    main.dispatch(main.parse_args(['--results']),tmp_path)
    assert '351 / 360' in capsys.readouterr().out


def test_incompatible_environment_rejected(monkeypatch,tmp_path):
    reports=tmp_path/'experiments'; reports.mkdir()
    (reports/'best_model_info.json').write_text(json.dumps({'python':'0.0.0'}))
    monkeypatch.setattr(model_persistence,'load_model',lambda *a:pytest.fail('must not deserialize'))
    with pytest.raises(ValueError,match='Python version differs'):
        model_persistence.load_recorded_model(tmp_path)


def test_invalid_cli_option_combinations():
    for args in [['--cv','--predict'],['--overwrite'],['--results','--sample-index','0'],['--predict','--sample-index','0','--pixels',*(['0']*64)]]:
        with pytest.raises(SystemExit) as exc:
            main.parse_args(args)
        assert exc.value.code==2


def test_menu_exit_and_training_cancel(monkeypatch,capsys):
    answers=iter(['bad','6','NO','0'])
    monkeypatch.setattr('builtins.input',lambda _:next(answers))
    monkeypatch.setattr(main,'has_artifacts',lambda _:True)
    monkeypatch.setattr(main,'dispatch',lambda *a:pytest.fail('should not run'))
    assert main.menu()==0
    assert 'Cancelled' in capsys.readouterr().out
