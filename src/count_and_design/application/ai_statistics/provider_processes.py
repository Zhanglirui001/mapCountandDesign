"""Production Agent1/2 entries; all provider sockets belong to killable children."""

from count_and_design.application.config import RenderConfig

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from threading import Lock

from .pdf_rendering import initialize_pdf_render_worker, render_high_resolution_page_worker
from .preprocessing import read_prepared_overall_image


def classify(payload, send):
    from .page_classification import EmbeddingPageClassificationProvider
    path, count, eor = payload
    result = EmbeddingPageClassificationProvider().classify(Path(path), count, eor=eor,
        on_progress=lambda done, total: send("progress", done, total))
    return result.pages, result.thumbnails, result.page_images.render_size


def validate(payload, send):
    from .validation import Agent4ValidationService
    return Agent4ValidationService().validate(*payload)


class RenderedPages(Mapping):
    """Parallel renders fetched lazily by the bounded preparation pipeline."""
    def __init__(self, path, numbers, cached, directory, send, pool):
        _render_config = RenderConfig.from_env()
        self.cached, self.send = dict(cached), send
        self.lock = Lock()
        self.futures = {}
        for number in numbers:
            if number in self.cached:
                continue
            prepared = read_prepared_overall_image(directory, number)
            if prepared is not None:
                self.cached[number] = prepared
                self.send("image", number, prepared)
            else:
                self.futures[number] = pool.submit(render_high_resolution_page_worker, number - 1, _render_config.render_page_width, _render_config.render_page_height)
        self.numbers = tuple(numbers)

    def __iter__(self):
        return iter(self.numbers)

    def __len__(self):
        return len(self.numbers)

    def __getitem__(self, number):
        with self.lock:
            if number in self.cached:
                return self.cached[number]
        image = self.futures[number].result()[1]
        with self.lock:
            self.cached[number] = image
        self.send("image", number, image)
        return image


def recognize_overall(payload, send):
    from .info_recognition.overall_site import Agent2OverallSiteRecognizer
    from ..config import DrawingClassificationConfig
    path, numbers, cached, directory, config, consolidate = payload
    workers = min(len(numbers), DrawingClassificationConfig.from_env().render_processes)
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_pdf_render_worker, initargs=(path,)) as pool:
        images = RenderedPages(path, numbers, cached, directory, send, pool)
        results = Agent2OverallSiteRecognizer(config=config, preprocess_dir=directory).recognize_pages(images,
            on_progress=lambda done, total: send("progress", done, total),
            on_partial=lambda items: send("partial", items), consolidate=consolidate)
        return results, images.cached
