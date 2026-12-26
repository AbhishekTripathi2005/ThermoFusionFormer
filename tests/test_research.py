import numpy as np
import pytest
from src.analytics import headline, table
from src.temporal_sampler import analyze_window, score_candidates
from src.inference import BEST, NOVELTY, FORK, Detector, load_selector, learned_selection, missing_files
from src.model_files import missing_onnx_files
from src.video_processor import read_window, process_video
import cv2


def frames():
    images=[]
    for i in range(9):
        image=np.zeros((100,160,3),np.uint8)
        cv2.circle(image,(30+8*i,50),3,(220,220,220),-1)
        images.append(image)
    return images


def test_csv_metrics():
    learned,fixed=headline()
    assert (learned.mAP50_mean,learned.mAP50_95_mean)==(47.07,17.87)
    assert (fixed.variant,fixed.mAP50_mean)==('fixed_g1',39.81)
    assert table('latency_benchmark_v5.csv').empty
    assert len(table('all_runs_per_seed.csv'))==60


def test_temporal_candidates():
    rows=analyze_window(frames())
    assert [tuple(x['offs']+1) for x in rows]==[(7,8,9),(5,7,9),(3,6,9),(1,5,9),(1,8,9),(3,8,9)]
    assert np.allclose(rows[4]['dt'],[7/8,1/8])
    scores=score_candidates(rows,{'alpha':.55,'beta':.35,'gamma':.25})
    assert np.isfinite(scores).all()
    with pytest.raises(ValueError): analyze_window(frames()[:8])


def test_invalid_video(tmp_path):
    broken=tmp_path/'broken.mp4'; broken.write_bytes(b'invalid')
    with pytest.raises(ValueError): read_window(broken)


@pytest.mark.skipif(not NOVELTY.exists(),reason='Authorized novelty weights absent')
def test_saved_selector():
    model=load_selector(); index,logits=learned_selection(analyze_window(frames()),model)
    assert index==np.argmax(logits) and len(logits)==6


@pytest.mark.skipif(bool(missing_files()),reason='Authorized model and fork absent')
def test_checkpoint_video(tmp_path):
    detector=Detector('cpu')
    path=tmp_path/'input.avi'; out=tmp_path/'annotated.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),5,(160,100))
    assert writer.isOpened()
    for frame in frames(): writer.write(frame)
    writer.release()
    assert len(read_window(path))==9
    df=process_video(path,out,detector,.25)
    assert len(df[df.status=='warming_up'])==8
    assert df[df.frame==9].positions.notna().all() and out.stat().st_size>0
    assert detector.channels==['neck_2','neck_3','neck_4']


def test_missing_checkpoint(monkeypatch,tmp_path):
    import src.model_files as inf
    monkeypatch.setattr(inf,'BEST',inf.ROOT/'nonexistent.pt')
    assert 'nonexistent.pt' in inf.missing_files()


def test_onnx_nms():
    from src.onnx_inference import raw_to_boxes
    raw=np.zeros((1,5,8400),np.float32)
    raw[0,:,:3]=np.array([[50,50,120],[50,50,120],[20,20,10],[20,20,10],[.9,.8,.7]],np.float32)
    output=raw_to_boxes(raw,.25)
    np.testing.assert_allclose(output[:,:5],[[40,40,60,60,.9],[115,115,125,125,.7]],atol=1e-5)


@pytest.mark.skipif(bool(missing_onnx_files()),reason='Authorized ONNX export absent')
def test_onnx_video(tmp_path):
    from src.onnx_inference import ONNXDetector
    model=ONNXDetector()
    path=tmp_path/'input.avi';out=tmp_path/'annotated.mp4'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),5,(160,100))
    assert writer.isOpened()
    for frame in frames(): writer.write(frame)
    writer.release()
    df=process_video(path,out,model,.05,max_frames=9)
    assert len(df[df.status=='warming_up'])==8
    assert df[df.frame==9].positions.notna().all() and out.stat().st_size>0
