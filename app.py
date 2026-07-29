import os
import re
import subprocess
import tempfile
from pathlib import Path

import streamlit as st
import yt_dlp
from docx import Document
from faster_whisper import BatchedInferencePipeline, WhisperModel


OUTPUT_FOLDER = Path("outputs")
MODEL_SIZE = "distil-small.en"
LANGUAGE = "en"
BATCH_SIZE = 8

PARAGRAPH_GAP = 3.0
MIN_PARAGRAPH_CHARS = 450
MAX_PARAGRAPH_CHARS = 1400
HARD_PARAGRAPH_CHARS = 1900


st.set_page_config(
    page_title="YouTube Transcriber",
    page_icon="🎧",
    layout="centered",
)


def time_to_seconds(time_text):
    time_text = time_text.strip()

    if not time_text:
        raise ValueError("Time cannot be empty.")

    try:
        parts = [int(part) for part in time_text.split(":")]
    except ValueError as error:
        raise ValueError("Time must contain only numbers and colons.") from error

    if len(parts) not in (1, 2, 3) or any(part < 0 for part in parts):
        raise ValueError("Use time format like 01:16:35 or 05:30.")

    if len(parts) > 1 and any(part >= 60 for part in parts[-2:]):
        raise ValueError("Minutes and seconds must be less than 60.")

    if len(parts) == 3:
        hours, minutes, seconds = parts
        return hours * 3600 + minutes * 60 + seconds

    if len(parts) == 2:
        minutes, seconds = parts
        return minutes * 60 + seconds

    return parts[0]


def seconds_to_time(total_seconds):
    total_seconds = int(total_seconds)
    hours = total_seconds // 3600
    remaining = total_seconds % 3600
    minutes = remaining // 60
    seconds = remaining % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def clean_filename(text):
    text = re.sub(r'[\\/*?:"<>|]', "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:80] if text else "youtube_transcript"


def youtube_dl_options(provider_hostport):
    provider_hostport = provider_hostport.strip()
    if not provider_hostport:
        raise RuntimeError(
            "The POT provider is not configured. Deploy this app using its "
            "Render Blueprint."
        )

    provider_url = provider_hostport
    if not provider_url.startswith(("http://", "https://")):
        provider_url = f"http://{provider_url}"

    return {
        "format": "bestaudio/best",
        "extractor_args": {
            "youtube": {"player_client": ["mweb"]},
            "youtubepot-bgutilhttp": {"base_url": [provider_url]},
        },
        "quiet": True,
        "no_warnings": True,
    }


def get_youtube_audio_url_and_title(youtube_url):
    provider_hostport = os.environ.get("POT_PROVIDER_HOSTPORT", "")
    with yt_dlp.YoutubeDL(youtube_dl_options(provider_hostport)) as ydl:
        info = ydl.extract_info(youtube_url, download=False)

    title = info.get("title", "YouTube Transcript")
    audio_url = info["url"]
    http_headers = info.get("http_headers", {})
    return audio_url, title, http_headers


def build_ffmpeg_command(
    audio_url, output_path, start_time, stop_time, http_headers=None
):
    start_seconds = time_to_seconds(start_time)
    stop_seconds = time_to_seconds(stop_time)

    if stop_seconds <= start_seconds:
        raise ValueError("Stop time must be after start time.")

    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        start_time,
    ]

    if http_headers:
        header_text = "".join(
            f"{name}: {value}\r\n" for name, value in http_headers.items()
        )
        command.extend(["-headers", header_text])

    command.extend(
        [
            "-i",
            audio_url,
            "-t",
            str(stop_seconds - start_seconds),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(output_path),
        ]
    )
    return command


def prepare_audio_clip(
    audio_url, output_path, start_time, stop_time, http_headers=None
):
    command = build_ffmpeg_command(
        audio_url, output_path, start_time, stop_time, http_headers
    )
    subprocess.run(command, check=True)


def clean_text(text):
    return " ".join(text.split())


def ends_sentence(text):
    return text.rstrip().endswith((".", "?", "!", '."', '?"', '!"'))


def format_transcript(segments):
    lines = []
    paragraph = []
    paragraph_chars = 0
    last_end = None

    for segment in segments:
        text = clean_text(segment.text)
        if not text:
            continue

        pause = segment.start - last_end if last_end is not None else 0
        current = " ".join(paragraph)
        should_break = paragraph and (
            (
                pause >= PARAGRAPH_GAP
                and paragraph_chars >= MIN_PARAGRAPH_CHARS
                and ends_sentence(current)
            )
            or (paragraph_chars >= MAX_PARAGRAPH_CHARS and ends_sentence(current))
            or paragraph_chars >= HARD_PARAGRAPH_CHARS
        )

        if should_break:
            lines.append(current)
            paragraph = []
            paragraph_chars = 0

        paragraph.append(text)
        paragraph_chars += len(text) + 1
        last_end = segment.end

    if paragraph:
        lines.append(" ".join(paragraph))

    return "\n\n".join(lines)


def transcribe_audio(pipeline, media_path, progress_bar, status_text):
    segments, info = pipeline.transcribe(
        str(media_path),
        language=LANGUAGE,
        batch_size=BATCH_SIZE,
        beam_size=1,
    )
    total_duration = max(info.duration, 1)
    collected = []

    for segment in segments:
        collected.append(segment)
        progress_bar.progress(min(segment.end / total_duration, 1.0))
        status_text.write(
            f"Transcribing: {segment.end / 60:.1f} of "
            f"{total_duration / 60:.1f} minutes"
        )

    progress_bar.progress(1.0)
    return collected


def save_docx(title, youtube_url, start_time, stop_time, text, path):
    document = Document()
    document.add_heading(title, level=1)
    document.add_paragraph(f"YouTube link: {youtube_url}")
    document.add_paragraph(f"Start time: {start_time}")
    document.add_paragraph(f"Stop time: {stop_time}")
    document.add_heading("Transcript", level=2)

    for block in text.split("\n\n"):
        document.add_paragraph(block)

    document.save(path)


@st.cache_resource
def load_model():
    try:
        import torch

        has_gpu = torch.cuda.is_available()
    except Exception:
        has_gpu = False

    device = "cuda" if has_gpu else "cpu"
    compute_type = "float16" if has_gpu else "int8"
    model = WhisperModel(
        MODEL_SIZE,
        device=device,
        compute_type=compute_type,
        cpu_threads=os.cpu_count(),
    )
    return BatchedInferencePipeline(model=model), device


st.title("YouTube Transcript Generator")
st.write(
    "Paste a YouTube link, choose the start and stop time, then download "
    "the transcript as a Word document."
)
st.info("Only use videos you own, have permission to transcribe, or are allowed to use.")

youtube_url = st.text_input(
    "YouTube link",
    value="https://www.youtube.com/watch?v=7h_L0Sc67bU&t=68s",
)
col1, col2 = st.columns(2)

with col1:
    start_time = st.text_input("Start time", value="01:16:35")

with col2:
    stop_time = st.text_input("Stop time", value="02:31:23")

docx_name = st.text_input("Word document name", value="Fervent 2.docx")

if st.button("Transcribe YouTube clip", type="primary"):
    try:
        if not youtube_url.strip():
            raise ValueError("Please enter a YouTube link.")

        start_seconds = time_to_seconds(start_time)
        stop_seconds = time_to_seconds(stop_time)
        clip_length = stop_seconds - start_seconds
        if clip_length <= 0:
            raise ValueError("Stop time must be after start time.")

        OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
        st.write(f"Clip length: {seconds_to_time(clip_length)}")

        with st.spinner("Getting YouTube audio..."):
            audio_url, title, http_headers = get_youtube_audio_url_and_title(
                youtube_url
            )
        st.success(f"Video found: {title}")

        with tempfile.TemporaryDirectory() as tmp:
            audio_clip_path = Path(tmp) / "youtube_clip.wav"

            with st.spinner("Preparing audio clip..."):
                prepare_audio_clip(
                    audio_url,
                    audio_clip_path,
                    start_time,
                    stop_time,
                    http_headers,
                )

            with st.spinner("Loading Whisper model..."):
                pipeline, device = load_model()
            st.write(f"Using device: {device}")

            progress_bar = st.progress(0)
            status_text = st.empty()
            segments = transcribe_audio(
                pipeline, audio_clip_path, progress_bar, status_text
            )

        transcript = format_transcript(segments)
        if not transcript:
            raise RuntimeError("No speech was detected in the selected clip.")

        requested_name = docx_name or "youtube_transcript.docx"
        if requested_name.lower().endswith(".docx"):
            requested_name = requested_name[:-5]
        safe_docx_name = clean_filename(requested_name) + ".docx"
        docx_path = OUTPUT_FOLDER / safe_docx_name
        save_docx(
            title, youtube_url, start_time, stop_time, transcript, docx_path
        )

        st.success("Transcript complete.")
        st.download_button(
            label="Download Word document",
            data=docx_path.read_bytes(),
            file_name=safe_docx_name,
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )

        with st.expander("Preview transcript"):
            st.write(transcript[:4000])

    except subprocess.CalledProcessError:
        st.error(
            "FFmpeg failed while preparing the audio. Check that the YouTube "
            "link is accessible and the times are valid."
        )
    except Exception as error:
        st.error(f"Something went wrong: {error}")
