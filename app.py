"""Local HTTP server for the Microplastic Counter desktop interface."""
import csv
import io
import json
import multiprocessing
import os
import threading
import webbrowser
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2

import counting
import training
from detector import find_candidates

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(HERE, 'results.json')      # the last folder that was counted
REVIEWED_FILE = os.path.join(HERE, 'reviewed.json')    # the images you have checked
UPLOADS = os.path.join(HERE, 'image folders')          # folders you upload on the page are kept here
PORT = 8765

# What the page shows. `images` holds one entry per counted image.
state = dict(folder='', images=[], running=False, done=0, total=0, message='')


def read_json(path, default):
    try:
        with open(path) as file:
            return json.load(file)
    except (OSError, ValueError):
        return default


def write_json(path, data):
    with open(path, 'w') as file:
        json.dump(data, file)


def count_folder(folder):
    """
    Counts every image in the folder. Runs in the background. A copy of each
    picture with its microplastics circled is saved in
    'marked pictures', with counts.csv and particles.csv beside them.
    """
    paths = counting.list_images(folder)
    reviewed = read_json(REVIEWED_FILE, {})
    state.update(folder=folder, images=[], running=True, done=0, total=len(paths), message='')
    images = []
    try:
        # one worker per processor core; your own reviews replace the model's marks
        jobs = [(path, reviewed.get(path), counting.marked_path(path, folder)) for path in paths]
        workers = ProcessPoolExecutor(mp_context=multiprocessing.get_context('spawn'))
        with workers:
            for path, result in zip(paths, workers.map(counting.count_one, jobs, chunksize=4)):
                state['done'] += 1
                if result is None:                     # a thumbnail
                    continue
                sample = counting.folder_of(path, folder)
                image = dict(result, image=os.path.relpath(path, folder), folder=sample,
                             bottle=counting.bottle_of(sample), checked=path in reviewed)
                images.append(image)
        state['images'] = images
        write_json(RESULTS_FILE, dict(folder=folder, images=images))
        save_kinds_files()
        if not images:
            state['message'] = 'No full-size images were found in that folder.'
    except Exception as problem:
        state['message'] = f'Counting stopped: {problem}'
    state['running'] = False


def marked_folder():
    return os.path.join(counting.MARKED_FOLDER, os.path.basename(os.path.abspath(state['folder'])))


def save_kinds_files():
    """Writes counts.csv and particles.csv next to the marked pictures."""
    if not state['images']:
        return
    os.makedirs(marked_folder(), exist_ok=True)
    with open(os.path.join(marked_folder(), 'counts.csv'), 'w', newline='') as file:
        file.write(counts_as_csv())
    with open(os.path.join(marked_folder(), 'particles.csv'), 'w', newline='') as file:
        file.write(particles_as_csv())


def save_review(index, marks):
    """
    Stores your corrected marks for one image, adds it to the training data,
    sorts your marks into the 7 kinds and saves the marked picture again.
    """
    image = state['images'][index]
    path = os.path.join(state['folder'], image['image'])
    picture = cv2.imread(path)
    candidates, _ = find_candidates(picture, counting.has_caption(path))
    particles = [mark for mark in marks if mark['on'] and not mark['band']]
    labels, missed = counting.match_particles(candidates, particles)
    training.save_reviewed_image(path, image['background'], candidates, labels, missed)

    marks = counting.sort_marks(marks, [c for c in candidates if not c['skip']])
    counting.save_marked_picture(picture, marks, counting.marked_path(path, state['folder']))
    image.update(marks=marks, checked=True, count=sum(mark['on'] for mark in marks),
                 kinds=counting.category_counts(marks))
    reviewed = read_json(REVIEWED_FILE, {})
    reviewed[path] = marks
    write_json(REVIEWED_FILE, reviewed)
    write_json(RESULTS_FILE, dict(folder=state['folder'], images=state['images']))
    save_kinds_files()
    return image['count']


def sub_folders(path):
    """The folders inside `path`, for the folder picker on the Count tab."""
    path = os.path.abspath(os.path.expanduser(path or '~'))
    try:
        names = [name for name in os.listdir(path)
                 if not name.startswith('.') and os.path.isdir(os.path.join(path, name))]
    except OSError:
        names = []
    return dict(path=path, parent=os.path.dirname(path), folders=sorted(names, key=counting.natural_order))


def clean_name(name):
    """A file or folder name that is safe to save (no slashes, no '..')."""
    name = name.strip().replace('/', '_').replace('\\', '_')
    return '' if name in ('', '.', '..') else name


def upload_target(folder, relative):
    """Where an uploaded picture goes: image folders/<folder>/<its place inside that folder>."""
    parts = [clean_name(part) for part in relative.replace('\\', '/').split('/')]
    parts = [part for part in parts if part]
    if not clean_name(folder) or not parts:
        return None
    return os.path.join(UPLOADS, clean_name(folder), *parts)


def save_upload(folder, relative, data):
    """Saves one uploaded picture, keeping the sub-folders it was in."""
    target = upload_target(folder, relative)
    if target is None:
        return False
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target + '.part', 'wb') as file:
        file.write(data)
    os.replace(target + '.part', target)
    return True


def uploaded_folders():
    """The folders uploaded before, newest first, for the list on the Count tab."""
    try:
        names = os.listdir(UPLOADS)
    except OSError:
        names = []
    found = []
    for name in names:
        path = os.path.join(UPLOADS, name)
        if name.startswith('.') or not os.path.isdir(path):
            continue
        found.append(dict(name=name, path=path, images=len(counting.list_images(path)),
                          time=os.path.getmtime(path)))
    return sorted(found, key=lambda item: -item['time'])


def kinds_of(image):
    """The count of each kind for one image (older results have none yet)."""
    return image.get('kinds') or counting.category_counts(image['marks'])


def counts_as_csv():
    """One row per image: its total and how many particles of each kind."""
    names = list(counting.category_counts([]).keys())
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(['bottle', 'folder', 'image', 'background', 'count', 'checked'] + names)
    for image in state['images']:
        kinds = kinds_of(image)
        writer.writerow([image['bottle'], image['folder'], image['image'], image['background'],
                         image['count'], 'yes' if image['checked'] else 'no'] + [kinds.get(n, 0) for n in names])
    return text.getvalue()


def particles_as_csv():
    """One row per counted particle: where it is and which kind it is."""
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(['bottle', 'folder', 'image', 'x', 'y', 'radius', 'kind number', 'kind'])
    for image in state['images']:
        for mark in image['marks']:
            if not mark['on']:
                continue
            if mark.get('band'):
                number, kind = '', 'glowing band'
            else:
                number = mark.get('cat', counting.NOT_SORTED)
                kind = counting.CATEGORIES.get(number, 'not sorted')
            writer.writerow([image['bottle'], image['folder'], image['image'],
                             mark['x'], mark['y'], mark['r'], number, kind])
    return text.getvalue()


class Page(BaseHTTPRequestHandler):

    def reply(self, body, kind='application/json'):
        if not isinstance(body, bytes):
            body = (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        address = urlparse(self.path)
        query = parse_qs(address.query)
        if address.path == '/':
            with open(os.path.join(HERE, 'page.html'), 'rb') as file:
                self.reply(file.read(), 'text/html; charset=utf-8')
        elif address.path == '/status':
            self.reply({key: state[key] for key in ('folder', 'running', 'done', 'total', 'message')})
        elif address.path == '/results':
            self.reply(dict(folder=state['folder'], images=state['images']))
        elif address.path == '/folders':
            self.reply(sub_folders(query.get('path', [''])[0]))
        elif address.path == '/uploads':
            self.reply(dict(folders=uploaded_folders(), current=state['folder']))
        elif address.path == '/image':
            image = state['images'][int(query['n'][0])]
            picture = cv2.imread(os.path.join(state['folder'], image['image']))
            self.reply(cv2.imencode('.jpg', picture, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(), 'image/jpeg')
        elif address.path == '/counts.csv':
            self.reply(counts_as_csv(), 'text/csv')
        elif address.path == '/particles.csv':
            self.reply(particles_as_csv(), 'text/csv')
        elif address.path == '/marked':
            # the marked copy of one picture, as saved on disk
            image = state['images'][int(query['n'][0])]
            saved = counting.marked_path(os.path.join(state['folder'], image['image']), state['folder'])
            if os.path.exists(saved):
                with open(saved, 'rb') as file:
                    self.reply(file.read(), 'image/jpeg')
            else:
                self.send_error(404)
        elif address.path == '/training':
            rows = training.read_rows()
            self.reply({kind: len({row['image'] for row in rows if row['background'] == kind})
                        for kind in ('dark', 'bright')})
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        address = urlparse(self.path)
        if address.path == '/upload':
            # one picture from a folder chosen on the page
            query = parse_qs(address.query)
            saved = save_upload(query.get('folder', [''])[0], query.get('path', [''])[0],
                                self.rfile.read(length))
            self.reply(dict(ok=saved, folder=os.path.join(UPLOADS, clean_name(query.get('folder', [''])[0]))))
            return
        sent = json.loads(self.rfile.read(length) or '{}')
        if self.path == '/count':
            folder = os.path.abspath(os.path.expanduser(sent.get('folder', '')))
            if state['running']:
                self.reply(dict(ok=False, message='A count is already running.'))
            elif not os.path.isdir(folder):
                self.reply(dict(ok=False, message='That folder does not exist.'))
            else:
                threading.Thread(target=count_folder, args=(folder,), daemon=True).start()
                self.reply(dict(ok=True))
        elif self.path == '/review':
            self.reply(dict(count=save_review(sent['index'], sent['marks'])))
        elif self.path == '/train':
            # reviews made with an older detector are measured again first
            remeasured = counting.remeasure_reviews(read_json(REVIEWED_FILE, {}))
            report = training.train()
            report['remeasured'] = remeasured
            counting.models = None                     # use the new model from now on
            self.reply(report)
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass                                           # keep the terminal quiet


if __name__ == '__main__':
    last = read_json(RESULTS_FILE, None)
    if last and os.path.isdir(last['folder']):
        state.update(folder=last['folder'], images=last['images'])
    server = ThreadingHTTPServer(('127.0.0.1', PORT), Page)
    address = f'http://127.0.0.1:{PORT}'
    print(f'Microplastic Counter is running at {address}')
    print('Leave this window open while you use it. Press Ctrl+C to stop.')
    threading.Timer(0.5, webbrowser.open, args=(address,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.')
