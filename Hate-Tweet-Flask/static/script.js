document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predict-form");
  const btn = document.getElementById("btn");
  const loading = document.getElementById("loading");
  const textarea = document.getElementById("tweetInput"); // استخدام الـ ID الموحد
  const charCount = document.getElementById("charCount");

  // 1. وظيفة لتحديث العداد
  const updateCharCount = () => {
    if (textarea && charCount) {
      const length = textarea.value.length;
      charCount.textContent = `${length} / 280`;

      if (length > 280) {
        charCount.classList.add("text-red-600", "font-bold", "bg-red-50");
        if (btn) btn.disabled = true;
      } else {
        charCount.classList.remove("text-red-600", "font-bold", "bg-red-50");
        if (btn) btn.disabled = false;
      }
    }
  };

  // 2. تحديث العداد فور تحميل الصفحة (لمعالجة النص العائد من السيرفر)
  updateCharCount();

  // 3. تحديث العداد عند الكتابة
  if (textarea) {
    textarea.addEventListener("input", updateCharCount);
  }

  // 4. إخفاء شاشة التحميل عند اكتمال تحميل الصفحة (متطلب أساسي)
  if (loading) {
    loading.classList.add("hidden");
    loading.classList.remove("animate-pulse");
  }

  // 5. معالجة إرسال النموذج
  if (form) {
    form.addEventListener("submit", (e) => {
      const text = (textarea.value || "").trim();
      const words = text.split(/\s+/).filter((word) => word.length > 0);

      // التحقق من صحة المدخلات
      if (text.length === 0) {
        e.preventDefault();
        alert("يرجى كتابة نص قبل البدء بالتحليل.");
        return;
      }

      if (words.length < 3) {
        e.preventDefault();
        alert("يجب أن يحتوي النص على 3 كلمات على الأقل لضمان دقة التحليل.");
        return;
      }

      // تفعيل حالة التحميل
      if (btn) {
        btn.disabled = true;
        btn.innerHTML = `
          <svg class="animate-spin h-5 w-5 text-white ml-2 inline-block" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
            <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
            <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
          </svg>
          جاري التحليل...
        `;
      }

      if (loading) {
        loading.classList.remove("hidden");
        loading.classList.add("animate-pulse");
      }
    });
  }
});
