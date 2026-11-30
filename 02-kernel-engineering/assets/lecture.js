(function () {
  'use strict';

  var body = document.body;
  var topbar = document.querySelector('.topbar');
  var progress = document.getElementById('progress');
  var backtop = document.querySelector('.backtop');
  var menuBtn = document.querySelector('.menu-btn');
  var overlay = document.querySelector('.overlay');
  var tocLinks = Array.prototype.slice.call(document.querySelectorAll('.toc a[href^="#"]'));
  var headings = tocLinks
    .map(function (link) {
      return document.getElementById(link.getAttribute('href').slice(1));
    })
    .filter(Boolean);

  function setActive(id) {
    tocLinks.forEach(function (link) {
      var isActive = link.getAttribute('href') === '#' + id;
      link.classList.toggle('active', isActive);
      if (isActive) {
        link.setAttribute('aria-current', 'true');
      } else {
        link.removeAttribute('aria-current');
      }
    });
  }

  var ticking = false;

  function onScroll() {
    if (ticking) return;
    ticking = true;
    window.requestAnimationFrame(function () {
      var doc = document.documentElement;
      var y = window.scrollY || doc.scrollTop;
      var max = doc.scrollHeight - window.innerHeight;

      if (progress) {
        progress.style.width = (max > 0 ? Math.min(100, (y / max) * 100) : 0) + '%';
      }

      if (backtop) {
        backtop.classList.toggle('show', y > 680);
      }

      var offset = (topbar ? topbar.offsetHeight : 58) + 48;
      var current = headings.length ? headings[0].id : '';
      for (var i = 0; i < headings.length; i += 1) {
        if (headings[i].getBoundingClientRect().top <= offset) {
          current = headings[i].id;
        } else {
          break;
        }
      }
      if (current) setActive(current);
      ticking = false;
    });
  }

  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', onScroll);
  onScroll();

  if (menuBtn) {
    menuBtn.addEventListener('click', function () {
      body.classList.toggle('nav-open');
      menuBtn.setAttribute('aria-expanded', body.classList.contains('nav-open') ? 'true' : 'false');
    });
  }

  if (overlay) {
    overlay.addEventListener('click', function () {
      body.classList.remove('nav-open');
      if (menuBtn) menuBtn.setAttribute('aria-expanded', 'false');
    });
  }

  tocLinks.forEach(function (link) {
    link.addEventListener('click', function () {
      body.classList.remove('nav-open');
      if (menuBtn) menuBtn.setAttribute('aria-expanded', 'false');
    });
  });

  document.addEventListener('keydown', function (event) {
    if (event.key === 'Escape') {
      body.classList.remove('nav-open');
      if (menuBtn) menuBtn.setAttribute('aria-expanded', 'false');
    }
  });

  function legacyCopy(text) {
    var area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.top = '-1000px';
    document.body.appendChild(area);
    area.select();
    try {
      document.execCommand('copy');
    } catch (error) {
      /* ignore */
    }
    document.body.removeChild(area);
  }

  Array.prototype.forEach.call(document.querySelectorAll('.copy-btn'), function (button) {
    button.addEventListener('click', function () {
      var block = button.closest('.code-block');
      var code = block ? block.querySelector('code') : null;
      if (!code) return;
      var text = code.innerText;
      var original = button.textContent;

      function done() {
        button.textContent = 'Đã chép';
        button.classList.add('copied');
        window.setTimeout(function () {
          button.textContent = original;
          button.classList.remove('copied');
        }, 1800);
      }

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, function () {
          legacyCopy(text);
          done();
        });
      } else {
        legacyCopy(text);
        done();
      }
    });
  });
})();
