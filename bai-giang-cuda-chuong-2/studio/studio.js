(function () {
  'use strict';

  var lessons = (window.CUDA_INTRO || []).concat(window.CUDA_LESSONS || []);

  if (window.CUDA_PRODUCTION) {
    lessons = lessons.concat(window.CUDA_PRODUCTION);
  }

  if (window.CUDA_LENSES) {
    lessons.forEach(function (lesson) {
      if (lesson.track && lesson.track !== 'foundation') return;
      var lens = window.CUDA_LENSES[lesson.id];
      if (lens) lesson.stations = lesson.stations.concat([lens]);
    });
  }

  lessons.forEach(function (lesson) {
    lesson.track = lesson.track || 'foundation';
  });

  var STORAGE_KEY = 'cuda-studio-v1';
  var state = loadState();

  var els = {
    lessonList: document.getElementById('lesson-list'),
    lessonSelect: document.getElementById('lesson-select'),
    main: document.getElementById('station'),
    topProgress: document.getElementById('top-progress'),
    progressFill: document.getElementById('progress-fill'),
    readingLink: document.getElementById('reading-link'),
    nbAnswers: document.getElementById('nb-answers'),
    nbCount: document.getElementById('nb-count'),
    questionList: document.getElementById('question-list'),
    questionInput: document.getElementById('question-input'),
    notebook: document.getElementById('notebook'),
    overlay: document.getElementById('overlay'),
    nbToggle: document.getElementById('nb-toggle'),
    railCount: document.querySelector('.rail-head span')
  };

  if (!lessons.length) {
    els.main.innerHTML = '<p>Chưa có nội dung.</p>';
    return;
  }

  if (els.railCount) els.railCount.textContent = String(lessons.length).padStart(2, '0');

  function freshState() {
    return {
      version: 1,
      lastLesson: lessons[0].id,
      lessons: {},
      questions: []
    };
  }

  function loadState() {
    try {
      var raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return freshState();
      var parsed = JSON.parse(raw);
      if (!parsed || !parsed.lessons) return freshState();
      return parsed;
    } catch (error) {
      return freshState();
    }
  }

  function saveState() {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch (error) {
      /* file:// hoặc chế độ riêng tư có thể chặn localStorage */
    }
  }

  function ensureLesson(lesson) {
    if (!state.lessons[lesson.id]) {
      state.lessons[lesson.id] = { current: 0, stations: {} };
    }
    var data = state.lessons[lesson.id];
    lesson.stations.forEach(function (station) {
      if (!data.stations[station.id]) {
        data.stations[station.id] = {
          text: '',
          choice: null,
          stance: null,
          confidence: 0,
          revealed: false,
          hints: 0,
          skipped: false
        };
      }
    });
    return data;
  }

  function lessonById(id) {
    return lessons.find(function (lesson) {
      return lesson.id === id;
    });
  }

  function currentLesson() {
    return lessonById(state.lastLesson) || lessons[0];
  }

  function stationState(lesson, station) {
    var data = ensureLesson(lesson);
    return data.stations[station.id];
  }

  function minChars(station) {
    if (typeof station.minChars === 'number') return station.minChars;
    if (station.type === 'reflect') return 20;
    if (station.type === 'search') return 30;
    return 15;
  }

  function answerLength(station, data) {
    return (data.text || '').trim().length;
  }

  function hasChoice(station, data) {
    return station.type !== 'choice' || data.choice !== null;
  }

  function hasStance(station, data) {
    return station.type !== 'critique' || data.stance !== null;
  }

  function canReveal(station, data) {
    if (!station.reveal) return false;
    return (
      answerLength(station, data) >= minChars(station) &&
      hasChoice(station, data) &&
      hasStance(station, data)
    );
  }

  function isDone(station, data) {
    if (data.skipped) return false;
    if (data.revealed) return true;
    if (station.type === 'choice' && data.choice !== null) return true;
    return answerLength(station, data) >= minChars(station);
  }

  function doneCount(lesson) {
    var data = ensureLesson(lesson);
    return lesson.stations.filter(function (station) {
      return isDone(station, data.stations[station.id]);
    }).length;
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function pct(value, total) {
    return total ? Math.round((value / total) * 100) : 0;
  }

  /* -------------------------------------------------------------- routing */

  function lessonFromHash() {
    var id = window.location.hash.replace('#', '');
    return lessonById(id);
  }

  function openLesson(id, options) {
    var lesson = lessonById(id);
    if (!lesson) return;
    state.lastLesson = lesson.id;
    ensureLesson(lesson);
    saveState();
    if (!options || !options.keepHash) {
      if (window.location.hash !== '#' + lesson.id) {
        history.replaceState(null, '', '#' + lesson.id);
      }
    }
    renderAll();
    window.scrollTo({ top: 0, behavior: 'auto' });
  }

  function currentStation() {
    var lesson = currentLesson();
    var data = ensureLesson(lesson);
    return lesson.stations[data.current] || null;
  }

  /* -------------------------------------------------------------- render */

  function renderAll() {
    var lesson = currentLesson();
    ensureLesson(lesson);
    renderRail();
    renderLessonHead();
    renderStation();
    renderNotebook();
    updateProgress();
    renderLessonSelect();
    if (els.readingLink) {
      els.readingLink.href = lesson.reference;
      els.readingLink.textContent = (lesson.referenceLabel || 'Đọc bản đầy đủ') + ' ↗';
    }
  }

  var groups = [
    { id: 'foundation', label: 'Nền tảng' },
    { id: 'production', label: 'Thực chiến' },
    { id: 'capstone', label: 'Capstone' }
  ];

  function renderLessonSelect() {
    if (!els.lessonSelect) return;
    if (els.lessonSelect.options.length !== lessons.length) {
      els.lessonSelect.innerHTML = groups
        .map(function (group) {
          var items = lessons.filter(function (lesson) {
            return lesson.track === group.id;
          });
          if (!items.length) return '';
          return (
            '<optgroup label="' +
            escapeHtml(group.label) +
            '">' +
            items
              .map(function (lesson) {
                return '<option value="' + escapeHtml(lesson.id) + '">' + escapeHtml(lesson.number + ' · ' + lesson.title) + '</option>';
              })
              .join('') +
            '</optgroup>'
          );
        })
        .join('');
    }
    els.lessonSelect.value = currentLesson().id;
  }

  function renderRail() {
    if (!els.lessonList) return;
    els.lessonList.innerHTML = groups
      .map(function (group) {
        var items = lessons.filter(function (lesson) {
          return lesson.track === group.id;
        });
        if (!items.length) return '';
        return (
          '<div class="rail-group-label">' +
          escapeHtml(group.label) +
          '</div>' +
          items
            .map(function (lesson, itemIndex) {
              var done = doneCount(lesson);
              var total = lesson.stations.length;
              var active = lesson.id === currentLesson().id;
              var railNum = lesson.track === 'foundation'
                ? String(itemIndex + 1).padStart(2, '0')
                : lesson.number;
              return (
                '<button class="rail-lesson' +
                (active ? ' active' : '') +
                '" type="button" data-lesson="' +
                lesson.id +
                '">' +
                '<span class="rail-num">' +
                railNum +
                '</span>' +
                '<span><span class="rail-title">' +
                escapeHtml(lesson.title) +
                '</span><span class="rail-meta"><span>' +
                done +
                '/' +
                total +
                '</span><span class="rail-bar"><i style="width:' +
                pct(done, total) +
                '%"></i></span></span></span>' +
                '</button>'
              );
            })
            .join('')
        );
      })
      .join('');

    Array.prototype.forEach.call(els.lessonList.querySelectorAll('[data-lesson]'), function (button) {
      button.addEventListener('click', function () {
        openLesson(button.getAttribute('data-lesson'));
      });
    });

    var active = els.lessonList.querySelector('.rail-lesson.active');
    var rail = document.querySelector('.lesson-rail');
    if (active && rail) {
      var activeBox = active.getBoundingClientRect();
      var railBox = rail.getBoundingClientRect();
      if (activeBox.bottom > railBox.bottom - 8) {
        rail.scrollTop += activeBox.bottom - railBox.bottom + 8;
      } else if (activeBox.top < railBox.top + 8) {
        rail.scrollTop -= railBox.top - activeBox.top + 8;
      }
    }
  }

  function renderLessonHead() {
    var lesson = currentLesson();
    var data = ensureLesson(lesson);
    var index = Math.min(data.current, lesson.stations.length - 1);
    var trackLabel =
      lesson.track === 'production'
        ? 'Thực chiến'
        : lesson.track === 'capstone'
        ? 'Capstone'
        : 'Học chủ động';
    els.main.innerHTML =
      '<header class="lesson-head">' +
      '<div class="lesson-head-top"><span>Bài ' +
      escapeHtml(lesson.number) +
      ' · ' +
      trackLabel +
      '</span><span>' +
      escapeHtml(lesson.time) +
      ' · ' +
      lesson.stations.length +
      ' trạm</span></div>' +
      '<h1>' +
      escapeHtml(lesson.title) +
      '</h1>' +
      '<p class="driving">' +
      escapeHtml(lesson.driving) +
      '</p>' +
      '<div class="lesson-meta"><span>' +
      (data.current >= lesson.stations.length
        ? 'Tổng kết'
        : 'Trạm ' + (index + 1) + ' / ' + lesson.stations.length) +
      '</span><a href="' +
      escapeHtml(lesson.reference) +
      '">' +
      escapeHtml(lesson.referenceLabel || 'Đọc lý thuyết') +
      ' ↗</a></div>' +
      '</header>' +
      '<div class="howto"><span>Viết trước</span><span>Mở góc nhìn</span><span>Ghi câu hỏi</span><span>Tìm nguồn</span></div>' +
      '<div id="station-slot"></div>';

    var slot = document.getElementById('station-slot');
    if (data.current >= lesson.stations.length) {
      slot.innerHTML = renderSummary();
      bindSummary();
    } else {
      slot.innerHTML = renderStationMarkup(lesson, lesson.stations[data.current]);
      bindStation(lesson, lesson.stations[data.current]);
    }
    updateProgress();
  }

  function renderStation() {
    var lesson = currentLesson();
    var slot = document.getElementById('station-slot');
    if (!slot) return;
    var data = ensureLesson(lesson);
    if (data.current >= lesson.stations.length) {
      slot.innerHTML = renderSummary();
      bindSummary();
    } else {
      slot.innerHTML = renderStationMarkup(lesson, lesson.stations[data.current]);
      bindStation(lesson, lesson.stations[data.current]);
    }
    // Cập nhật "Trạm x / y" trong header
    var headMeta = document.querySelector('.lesson-head .lesson-meta span');
    if (headMeta) {
      headMeta.textContent =
        data.current >= lesson.stations.length
          ? 'Tổng kết'
          : 'Trạm ' + (data.current + 1) + ' / ' + lesson.stations.length;
    }
  }

  function renderStationMarkup(lesson, station) {
    var data = stationState(lesson, station);
    var index = ensureLesson(lesson).current;
    var total = lesson.stations.length;
    var length = answerLength(station, data);
    var min = minChars(station);

    var queries = '';
    if (station.type === 'search' && station.queries) {
      queries =
        '<div class="station-body"><ul>' +
        station.queries
          .map(function (query) {
            return '<li><a href="' + escapeHtml(query.url) + '" target="_blank" rel="noopener">' + escapeHtml(query.label) + ' ↗</a></li>';
          })
          .join('') +
        '</ul></div>';
    }

    var claim = '';
    if (station.type === 'critique' && station.claim) {
      claim = '<blockquote>' + escapeHtml(station.claim) + '</blockquote>';
    }

    var options = '';
    if (station.type === 'choice' && station.options) {
      options =
        '<div class="options" role="group" aria-label="Các lựa chọn">' +
        station.options
          .map(function (option, optionIndex) {
            var selected = data.choice === optionIndex;
            var cls = 'option';
            if (selected) cls += option.correct ? ' correct' : ' wrong';
            return (
              '<button class="' +
              cls +
              '" type="button" data-choice="' +
              optionIndex +
              '"' +
              (selected ? ' aria-pressed="true"' : '') +
              '><span class="letter">' +
              String.fromCharCode(65 + optionIndex) +
              '</span><span>' +
              escapeHtml(option.text) +
              '</span></button>'
            );
          })
          .join('') +
        '</div>';

      if (data.choice !== null) {
        var chosen = station.options[data.choice];
        options +=
          '<p class="option-feedback">' +
          (chosen.correct ? '<strong>Đúng.</strong> ' : '<strong>Chưa đúng.</strong> ') +
          escapeHtml(chosen.explain) +
          '</p>';
      }
    }

    var stances = '';
    if (station.type === 'critique' && station.stances) {
      stances =
        '<div class="options" role="group" aria-label="Lập trường">' +
        station.stances
          .map(function (stance) {
            var selected = data.stance === stance;
            return (
              '<button class="option' +
              (selected ? ' selected' : '') +
              '" type="button" data-stance="' +
              escapeHtml(stance) +
              '"' +
              (selected ? ' aria-pressed="true"' : '') +
              '><span class="letter">§</span><span>' +
              escapeHtml(stance) +
              '</span></button>'
            );
          })
          .join('') +
        '</div>';
    }

    var hintsHtml = '';
    if (station.hints && data.hints > 0) {
      hintsHtml =
        '<div class="hint-box">' +
        station.hints
          .slice(0, data.hints)
          .map(function (hint) {
            return '<div>— ' + escapeHtml(hint) + '</div>';
          })
          .join('') +
        '</div>';
    }

    var insight = '';
    if (station.reveal && data.revealed) {
      insight =
        '<div class="insight visible"><span class="insight-label">Góc nhìn kỹ thuật</span>' +
        station.reveal +
        '<div class="insight-caution">Đây là một cách lý giải, không phải chân lý cuối. Hãy tìm một trường hợp nó sai.</div>' +
        '<div class="insight-source">Nguồn: ' +
        escapeHtml(station.source || '') +
        '</div>' +
        '<div class="insight-actions"><button type="button" data-insight-clear>Đã rõ</button><button type="button" data-insight-question>Còn thắc mắc → ghi vào sổ tay</button></div></div>';
    }

    var revealDisabled = canReveal(station, data) ? '' : ' disabled';
    var revealLabel = data.revealed ? 'Đã mở góc nhìn' : 'Mở góc nhìn kỹ thuật';
    var nextLabel = index >= total - 1 ? 'Xem tổng kết →' : 'Trạm tiếp →';
    var canNext = length > 0 || data.choice !== null || data.stance !== null || data.skipped;
    var nextDisabled = canNext ? '' : ' disabled';
    var skip = station.type === 'reflect' ? '' : '<button class="btn quiet" id="skip-btn" type="button">Bỏ qua trạm này</button>';
    var revealButton =
      station.reveal && !data.revealed
        ? '<button class="btn" id="reveal-btn" type="button"' + revealDisabled + '>' + revealLabel + '</button>'
        : '';
    var hintButton =
      station.hints && station.hints.length
        ? '<button class="btn quiet" id="hint-btn" type="button"' +
          (data.hints >= station.hints.length ? ' disabled' : '') +
          '>Gợi ý' +
          (data.hints ? ' (' + data.hints + '/' + station.hints.length + ')' : '') +
          '</button>'
        : '';
    var unlock =
      station.reveal && !data.revealed && !canReveal(station, data)
        ? '<span class="unlock-note">Viết ít nhất ' +
          min +
          ' ký tự' +
          (station.type === 'critique' ? ' và chọn lập trường' : '') +
          ' để mở góc nhìn.</span>'
        : '';

    var answerLabel =
      station.type === 'choice'
        ? station.answerLabel || 'Vì sao bạn chọn đáp án đó?'
        : station.type === 'reflect'
        ? 'Ghi chú của bạn'
        : 'Câu trả lời của bạn';

    var placeholder = station.placeholder || 'Viết ra đã...';
    var charHint =
      length >= min
        ? length + ' ký tự — đủ để mở'
        : length + ' / ' + min + ' ký tự tối thiểu';

    var confidence = [1, 2, 3, 4, 5]
      .map(function (value) {
        return (
          '<button type="button" class="' +
          (data.confidence === value ? 'on' : '') +
          '" data-confidence="' +
          value +
          '" aria-label="Tự tin ' +
          value +
          '/5">' +
          value +
          '</button>'
        );
      })
      .join('');

    return (
      '<section class="station" aria-labelledby="station-title">' +
      '<div class="station-top"><span class="dot"></span><span>Trạm ' +
      String(index + 1).padStart(2, '0') +
      ' / ' +
      String(total).padStart(2, '0') +
      '</span><span class="type">' +
      escapeHtml(station.kicker || '') +
      '</span><span class="spacer"></span></div>' +
      '<h2 id="station-title">' +
      escapeHtml(station.title) +
      '</h2>' +
      '<div class="station-body">' +
      station.body +
      '</div>' +
      claim +
      queries +
      options +
      stances +
      '<div class="response">' +
      '<div class="response-label"><span>' +
      escapeHtml(answerLabel) +
      '</span><span>tự động lưu</span></div>' +
      '<textarea id="answer" aria-label="' +
      escapeHtml(answerLabel) +
      '" placeholder="' +
      escapeHtml(placeholder) +
      '">' +
      escapeHtml(data.text || '') +
      '</textarea>' +
      '<div class="response-foot"><span class="char-hint' +
      (length >= min ? ' ok' : '') +
      '" id="char-hint">' +
      charHint +
      '</span><div class="confidence"><span>Tự tin</span>' +
      confidence +
      '</div></div>' +
      '</div>' +
      '<div class="station-actions">' +
      revealButton +
      hintButton +
      skip +
      unlock +
      '</div>' +
      hintsHtml +
      insight +
      '<div class="station-nav"><button class="btn ghost" id="prev-btn" type="button"' +
      (index === 0 ? ' disabled' : '') +
      '>← Trạm trước</button><button class="btn primary" id="next-btn" type="button"' +
      nextDisabled +
      '>' +
      nextLabel +
      '</button></div>' +
      '</section>'
    );
  }

  function bindStation(lesson, station) {
    var data = stationState(lesson, station);
    var textarea = document.getElementById('answer');
    var revealBtn = document.getElementById('reveal-btn');
    var nextBtn = document.getElementById('next-btn');
    var prevBtn = document.getElementById('prev-btn');
    var hintBtn = document.getElementById('hint-btn');

    function refreshControls() {
      var length = answerLength(station, data);
      var min = minChars(station);
      var charHint = document.getElementById('char-hint');
      if (charHint) {
        charHint.textContent =
          length >= min ? length + ' ký tự — đủ để mở' : length + ' / ' + min + ' ký tự tối thiểu';
        charHint.classList.toggle('ok', length >= min);
      }
      if (revealBtn) revealBtn.disabled = !canReveal(station, data);
      if (nextBtn) {
        nextBtn.disabled = !(
          length > 0 ||
          data.choice !== null ||
          data.stance !== null ||
          data.skipped
        );
      }
      var unlock = document.querySelector('.unlock-note');
      if (unlock) unlock.style.display = canReveal(station, data) ? 'none' : '';
      updateProgress();
    }

    if (textarea) {
      var notebookTimer = null;
      textarea.addEventListener('input', function () {
        data.text = textarea.value;
        saveState();
        refreshControls();
        window.clearTimeout(notebookTimer);
        notebookTimer = window.setTimeout(renderNotebook, 250);
      });
    }

    if (revealBtn) {
      revealBtn.addEventListener('click', function () {
        if (!canReveal(station, data)) return;
        data.revealed = true;
        saveState();
        renderStation();
        updateProgress();
        var insight = document.querySelector('.insight');
        if (insight) insight.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    }

    if (hintBtn) {
      hintBtn.addEventListener('click', function () {
        if (!station.hints) return;
        data.hints = Math.min(station.hints.length, (data.hints || 0) + 1);
        saveState();
        renderStation();
      });
    }

    var skipBtn = document.getElementById('skip-btn');
    if (skipBtn) {
      skipBtn.addEventListener('click', function () {
        data.skipped = true;
        saveState();
        goNext();
      });
    }

    Array.prototype.forEach.call(document.querySelectorAll('[data-choice]'), function (button) {
      button.addEventListener('click', function () {
        data.choice = Number(button.getAttribute('data-choice'));
        saveState();
        renderStation();
      });
    });

    Array.prototype.forEach.call(document.querySelectorAll('[data-stance]'), function (button) {
      button.addEventListener('click', function () {
        data.stance = button.getAttribute('data-stance');
        saveState();
        renderStation();
      });
    });

    Array.prototype.forEach.call(document.querySelectorAll('[data-confidence]'), function (button) {
      button.addEventListener('click', function () {
        data.confidence = Number(button.getAttribute('data-confidence'));
        saveState();
        renderStation();
      });
    });

    Array.prototype.forEach.call(document.querySelectorAll('[data-insight-clear]'), function (button) {
      button.addEventListener('click', function () {
        data.revealed = true;
        saveState();
        renderStation();
        updateProgress();
      });
    });

    Array.prototype.forEach.call(document.querySelectorAll('[data-insight-question]'), function (button) {
      button.addEventListener('click', function () {
        openNotebook();
        if (els.questionInput && !els.questionInput.value.trim()) {
          els.questionInput.value = 'Về trạm “' + station.title + '”: ';
          els.questionInput.focus();
          els.questionInput.setSelectionRange(els.questionInput.value.length, els.questionInput.value.length);
        }
      });
    });

    if (nextBtn) {
      nextBtn.addEventListener('click', function () {
        if (nextBtn.disabled) return;
        goNext();
      });
    }

    if (prevBtn) {
      prevBtn.addEventListener('click', function () {
        var lessonData = ensureLesson(lesson);
        if (lessonData.current > 0) {
          lessonData.current -= 1;
          saveState();
          renderLessonHead();
          renderNotebook();
          window.scrollTo({ top: 0, behavior: 'auto' });
        }
      });
    }

    if (textarea) {
      textarea.addEventListener('keydown', function (event) {
        if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
          event.preventDefault();
          if (nextBtn && !nextBtn.disabled) goNext();
        }
      });
    }
  }

  function goNext() {
    var lesson = currentLesson();
    var data = ensureLesson(lesson);
    if (data.current >= lesson.stations.length) {
      renderLessonHead();
      return;
    }
    data.current += 1;
    saveState();
    renderLessonHead();
    renderNotebook();
    window.scrollTo({ top: 0, behavior: 'auto' });
  }

  function renderSummary() {
    var lesson = currentLesson();
    var data = ensureLesson(lesson);
    var done = doneCount(lesson);
    var total = lesson.stations.length;
    var questions = state.questions.filter(function (question) {
      return question.lessonId === lesson.id;
    });
    var reflect = lesson.stations.filter(function (station) {
      return station.type === 'reflect';
    })[0];
    var reflectText = reflect ? (data.stations[reflect.id].text || '').trim() : '';
    var index = lessons.findIndex(function (item) {
      return item.id === lesson.id;
    });
    var next = lessons[index + 1];

    return (
      '<section class="summary">' +
      '<div class="summary-kicker">Hoàn thành · Bài ' +
      escapeHtml(lesson.number) +
      '</div>' +
      '<h2>Bạn vừa đi qua ' +
      total +
      ' trạm.</h2>' +
      '<p class="summary-lede">Đừng đọc lại ngay. Nhìn lại những gì bạn đã viết, đặc biệt là những chỗ bạn còn do dự. Đó mới là điểm bắt đầu của lần học tiếp theo.</p>' +
      '<div class="summary-stats">' +
      '<div class="summary-stat"><b>' +
      done +
      '/' +
      total +
      '</b><span>trạm đã chạm</span></div>' +
      '<div class="summary-stat"><b>' +
      questions.length +
      '</b><span>câu hỏi mang theo</span></div>' +
      '<div class="summary-stat"><b>' +
      (reflectText ? '01' : '00') +
      '</b><span>ghi chú phản tư</span></div>' +
      '</div>' +
      (questions.length
        ? '<div class="summary-questions"><h3>Câu hỏi của bạn</h3><ul>' +
          questions
            .map(function (question) {
              return '<li>' + escapeHtml(question.text) + '</li>';
            })
            .join('') +
          '</ul></div>'
        : '<div class="summary-questions"><h3>Câu hỏi của bạn</h3><p class="nb-empty">Chưa có. Hãy thêm ít nhất một điều bạn vẫn chưa chắc — đó là mục tiêu cho lần tìm kiếm tới.</p></div>') +
      (reflectText
        ? '<div class="summary-questions"><h3>Điều bạn mang theo</h3><p style="margin:0;font-size:14px;line-height:1.7;white-space:pre-wrap">' +
          escapeHtml(reflectText) +
          '</p></div>'
        : '') +
      '<div class="summary-actions">' +
      (next
        ? '<a class="btn primary" href="#' + next.id + '">Bài ' + escapeHtml(next.number) + ' →</a>'
        : '<a class="btn primary" href="../index.html">Về mục lục chương →</a>') +
      '<a class="btn ghost" href="' +
      escapeHtml(lesson.reference) +
      '">' +
      escapeHtml(lesson.referenceLabel || 'Đọc bản đầy đủ') +
      '</a>' +
      '<button class="btn quiet" type="button" id="restart-lesson">Làm lại bài này</button>' +
      '</div>' +
      '</section>'
    );
  }

  function bindSummary() {
    var restart = document.getElementById('restart-lesson');
    if (restart) {
      restart.addEventListener('click', function () {
        if (!window.confirm('Xóa câu trả lời của bài này và làm lại từ đầu?')) return;
        var lesson = currentLesson();
        state.lessons[lesson.id] = { current: 0, stations: {} };
        ensureLesson(lesson);
        saveState();
        renderAll();
      });
    }
  }

  /* ------------------------------------------------------------ notebook */

  function renderNotebook() {
    var lesson = currentLesson();
    var data = ensureLesson(lesson);
    var entries = [];

    lesson.stations.forEach(function (station, index) {
      var stationData = data.stations[station.id];
      if (!stationData || !stationData.text.trim()) return;
      entries.push(
        '<button class="nb-entry" type="button" data-jump="' +
          index +
          '"><span class="nb-entry-head">' +
          String(index + 1).padStart(2, '0') +
          ' · ' +
          escapeHtml(station.kicker || '') +
          '</span><span class="nb-entry-text">' +
          escapeHtml(stationData.text.trim().replace(/\s+/g, ' ')) +
          '</span></button>'
      );
    });

    els.nbAnswers.innerHTML = entries.length
      ? entries.join('')
      : '<p class="nb-empty">Chưa có ghi chú. Mỗi câu bạn viết sẽ xuất hiện ở đây.</p>';

    Array.prototype.forEach.call(els.nbAnswers.querySelectorAll('[data-jump]'), function (button) {
      button.addEventListener('click', function () {
        data.current = Number(button.getAttribute('data-jump'));
        saveState();
        renderLessonHead();
        renderNotebook();
        closeNotebook();
        window.scrollTo({ top: 0, behavior: 'auto' });
      });
    });

    var questions = state.questions.filter(function (question) {
      return question.lessonId === lesson.id;
    });
    els.questionList.innerHTML = questions.length
      ? questions
          .map(function (question) {
            return (
              '<div class="question-item"><span>— ' +
              escapeHtml(question.text) +
              '</span><button type="button" data-remove-question="' +
              question.id +
              '" aria-label="Xóa câu hỏi">×</button></div>'
            );
          })
          .join('')
      : '<p class="nb-empty">Điều gì bạn vẫn chưa chắc? Ghi lại để tìm sau.</p>';

    Array.prototype.forEach.call(els.questionList.querySelectorAll('[data-remove-question]'), function (button) {
      button.addEventListener('click', function () {
        var id = button.getAttribute('data-remove-question');
        state.questions = state.questions.filter(function (question) {
          return question.id !== id;
        });
        saveState();
        renderNotebook();
      });
    });

    els.nbCount.textContent = String(entries.length + questions.length);
  }

  function addQuestion() {
    if (!els.questionInput) return;
    var text = els.questionInput.value.trim();
    if (!text) return;
    state.questions.push({
      id: String(Date.now()) + Math.random().toString(16).slice(2),
      lessonId: currentLesson().id,
      text: text
    });
    els.questionInput.value = '';
    saveState();
    renderNotebook();
  }

  /* ------------------------------------------------------------- progress */

  function updateProgress() {
    var lesson = currentLesson();
    var done = doneCount(lesson);
    var total = lesson.stations.length;
    if (els.topProgress) els.topProgress.textContent = done + ' / ' + total + ' trạm';
    if (els.progressFill) els.progressFill.style.width = pct(done, total) + '%';
    var active = els.lessonList && els.lessonList.querySelector('.rail-lesson.active');
    if (active) {
      var meta = active.querySelector('.rail-meta span');
      var bar = active.querySelector('.rail-bar i');
      if (meta) meta.textContent = done + '/' + total;
      if (bar) bar.style.width = pct(done, total) + '%';
    }
  }

  /* --------------------------------------------------------------- export */

  function exportNotes() {
    var lesson = currentLesson();
    var data = ensureLesson(lesson);
    var lines = [];
    lines.push('# CUDA Studio — Bài ' + lesson.number + ' · ' + lesson.title);
    lines.push('');
    lines.push('> ' + lesson.driving);
    lines.push('');
    lines.push('Ngày: ' + new Date().toLocaleDateString('vi-VN'));
    lines.push('');
    lines.push('---');
    lines.push('');

    lesson.stations.forEach(function (station, index) {
      var stationData = data.stations[station.id];
      lines.push('## Trạm ' + (index + 1) + ' — ' + station.title);
      lines.push('');
      if (station.type === 'choice' && stationData.choice !== null) {
        lines.push('**Lựa chọn:** ' + station.options[stationData.choice].text);
        lines.push('');
      }
      if (station.type === 'critique' && stationData.stance) {
        lines.push('**Lập trường:** ' + stationData.stance);
        lines.push('');
      }
      lines.push('**Bạn viết:**');
      lines.push('');
      lines.push(stationData.text.trim() || '_(chưa viết)_');
      lines.push('');
      if (stationData.revealed && station.reveal) {
        lines.push('**Góc nhìn kỹ thuật:**');
        lines.push('');
        lines.push(station.reveal.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim());
        lines.push('');
        if (station.source) {
          lines.push('_Nguồn: ' + station.source + '_');
          lines.push('');
        }
      }
      lines.push('---');
      lines.push('');
    });

    var questions = state.questions.filter(function (question) {
      return question.lessonId === lesson.id;
    });
    lines.push('## Câu hỏi của tôi');
    lines.push('');
    if (questions.length) {
      questions.forEach(function (question) {
        lines.push('- ' + question.text);
      });
    } else {
      lines.push('_(chưa có)_');
    }
    lines.push('');
    lines.push('## Ghi chú');
    lines.push('');
    lines.push('_Dán thêm nguồn, phản ví dụ và câu hỏi mở của bạn ở đây._');

    var blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    var url = URL.createObjectURL(blob);
    var anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = 'cuda-studio-' + lesson.id + '.md';
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
    window.setTimeout(function () {
      URL.revokeObjectURL(url);
    }, 1000);
  }

  /* --------------------------------------------------------------- mobile */

  function openNotebook() {
    document.body.classList.add('nb-open');
  }

  function closeNotebook() {
    document.body.classList.remove('nb-open');
  }

  /* ----------------------------------------------------------------- init */

  function init() {
    if (els.nbToggle) {
      els.nbToggle.addEventListener('click', function () {
        document.body.classList.toggle('nb-open');
      });
    }
    if (els.overlay) els.overlay.addEventListener('click', closeNotebook);
    var nbClose = document.getElementById('nb-close');
    if (nbClose) nbClose.addEventListener('click', closeNotebook);
    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape') closeNotebook();
    });

    if (els.questionInput) {
      els.questionInput.addEventListener('keydown', function (event) {
        if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
          event.preventDefault();
          addQuestion();
        }
      });
    }
    var add = document.getElementById('add-question');
    if (add) add.addEventListener('click', addQuestion);

    ['export-top', 'export-side'].forEach(function (id) {
      var button = document.getElementById(id);
      if (button) button.addEventListener('click', exportNotes);
    });

    var reset = document.getElementById('reset-btn');
    if (reset) {
      reset.addEventListener('click', function () {
        if (!window.confirm('Xóa toàn bộ câu trả lời và câu hỏi của phiên này?')) return;
        state = freshState();
        saveState();
        renderAll();
      });
    }

    if (els.lessonSelect) {
      els.lessonSelect.addEventListener('change', function () {
        openLesson(els.lessonSelect.value);
      });
    }

    var fromHash = lessonFromHash();
    if (fromHash) {
      state.lastLesson = fromHash.id;
    } else if (!lessonById(state.lastLesson)) {
      state.lastLesson = lessons[0].id;
    }

    ensureLesson(currentLesson());
    renderAll();

    window.addEventListener('hashchange', function () {
      var lesson = lessonFromHash();
      if (lesson && lesson.id !== currentLesson().id) {
        state.lastLesson = lesson.id;
        ensureLesson(lesson);
        saveState();
        renderAll();
      }
    });
  }

  init();
})();
